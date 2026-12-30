from typing import List, Optional, Union

from diffusers import CogVideoXPipeline
from diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl_img2img import retrieve_latents
from diffusers.utils.torch_utils import randn_tensor
from PIL import Image
import torch

from ..utils import batch_dict_to_tensor, batch_tensor_to_dict, noise_prev, video_mask_to_tokens
from ..utils.cogvideox import register_attr


BATCH_ORDER = ["uncond", "reference_cond", "subject_cond", "cond"]


class SaV2VCogVideoXPipeline(CogVideoXPipeline):  # diffusers==0.35.2

    def prepare_latents(
        self, video,
        batch_size, num_channels_latents, num_frames, height, width,
        dtype, device, generator=None,
    ):
        shape = (
            batch_size,
            (num_frames - 1) // self.vae_scale_factor_temporal + 1,
            num_channels_latents,
            height // self.vae_scale_factor_spatial,
            width // self.vae_scale_factor_spatial,
        )

        # Sampled even when only the video latents are needed: this advances the generator,
        # so skipping it would change the results for a given seed
        noise = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
        noise = noise * self.scheduler.init_noise_sigma
        if video is None:
            return noise, None

        video = video.to(device=device, dtype=dtype)
        latents = retrieve_latents(self.vae.encode(video), generator)
        latents = latents.to(dtype).permute(0, 2, 1, 3, 4)  # [B, F, C, H, W]
        return noise, self.vae_scaling_factor_image * latents

    @torch.no_grad()
    def __call__(
        self,
        prompt: Union[str, List[str]],
        reference_prompt: Union[str, List[str]],
        subject_prompt: Union[str, List[str]],
        reference_video: List[Image.Image],
        subject_image: Image.Image,
        reference_mask: List[Image.Image],
        subject_mask: Image.Image,
        negative_prompt: Optional[str] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_frames: Optional[int] = None,
        num_inference_steps: int = 50,
        control_stop_step: int = 25,
        guidance_scale: float = 6,
        generator: Optional[torch.Generator] = None,
        max_sequence_length: int = 226,
    ):
        height = height or self.transformer.config.sample_height * self.vae_scale_factor_spatial
        width = width or self.transformer.config.sample_width * self.vae_scale_factor_spatial
        num_frames = num_frames or self.transformer.config.sample_frames

        self.check_inputs(prompt, height, width, negative_prompt, None)
        device = self._execution_device

        # 1. Encode prompts
        prompt_embeds, negative_prompt_embeds = self.encode_prompt(
            prompt, negative_prompt, max_sequence_length=max_sequence_length, device=device,
        )
        reference_prompt_embeds, _ = self.encode_prompt(
            reference_prompt, do_classifier_free_guidance=False,
            max_sequence_length=max_sequence_length, device=device,
        )
        subject_prompt_embeds, _ = self.encode_prompt(
            subject_prompt, do_classifier_free_guidance=False,
            max_sequence_length=max_sequence_length, device=device,
        )
        all_prompt_embeds = {
            "uncond": negative_prompt_embeds,
            "reference_cond": reference_prompt_embeds,
            "subject_cond": subject_prompt_embeds,
            "cond": prompt_embeds,
        }

        # 2. Prepare timesteps
        self.scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = self.scheduler.timesteps

        # 3. Prepare latents
        latents_args = (
            1, self.transformer.config.in_channels, num_frames, height, width,
            prompt_embeds.dtype, device, generator,
        )
        latents, _ = self.prepare_latents(None, *latents_args)

        # Videos are preprocessed to [batch, channel, frame, height, width] in [-1, 1]
        reference_video = self.video_processor.preprocess_video(reference_video, height=height, width=width)
        reference_video = reference_video[:, :, :num_frames]
        _, clean_reference_latents = self.prepare_latents(reference_video, *latents_args)

        reference_mask = self.video_processor.preprocess_video(reference_mask, height=height, width=width)
        reference_mask = -reference_mask[:, :, :num_frames]  # Inverted to select the background

        # Repeat the subject image and mask over time to treat them as videos
        subject_image = self.video_processor.preprocess_video([subject_image] * num_frames, height=height, width=width)
        _, clean_subject_latents = self.prepare_latents(subject_image, *latents_args)

        subject_mask = self.video_processor.preprocess_video([subject_mask] * num_frames, height=height, width=width)

        # Resize the masks to the resolution of the attention features
        patch_size = self.transformer.config.patch_size
        token_grid = (latents.size(1), latents.size(3) // patch_size, latents.size(4) // patch_size)
        reference_mask = video_mask_to_tokens(reference_mask, token_grid).to(device, prompt_embeds.dtype)
        subject_mask = video_mask_to_tokens(subject_mask, token_grid).to(device, prompt_embeds.dtype)

        # All branches start from the same noise
        reference_latents = subject_latents = latents

        # 4. Create rotary embeddings
        image_rotary_emb = (
            self._prepare_rotary_positional_embeddings(height, width, latents.size(1), device)
            if self.transformer.config.use_rotary_positional_embeddings
            else None
        )

        # 5. Denoising loop
        batch_order = list(BATCH_ORDER)

        for i, t in enumerate(self.progress_bar(timesteps)):
            # Stop denoising the reference and subject branches once control is over
            if i == control_stop_step:
                batch_order.remove("reference_cond")
                batch_order.remove("subject_cond")

            register_attr(
                self, t=t.item(), t_idx=i, batch_order=batch_order,
                num_frames=latents.size(1), reference_mask=reference_mask, subject_mask=subject_mask,
            )

            all_latents = {
                "uncond": latents,
                "reference_cond": reference_latents,
                "subject_cond": subject_latents,
                "cond": latents,
            }
            latent_model_input = self.scheduler.scale_model_input(batch_dict_to_tensor(all_latents, batch_order), t)

            with self.transformer.cache_context("cond_uncond"):
                noise_pred = self.transformer(
                    hidden_states=latent_model_input,
                    encoder_hidden_states=batch_dict_to_tensor(all_prompt_embeds, batch_order),
                    timestep=t.expand(1),
                    image_rotary_emb=image_rotary_emb,
                    return_dict=False,
                )[0].float()

            # Classifier-free guidance
            all_noise_pred = batch_tensor_to_dict(noise_pred, batch_order)
            noise_pred = all_noise_pred["uncond"] + guidance_scale * (all_noise_pred["cond"] - all_noise_pred["uncond"])

            # x_t -> x_t-1
            latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
            latents = latents.to(prompt_embeds.dtype)

            # The reference and subject latents are re-noised from the clean latents at every step
            reference_latents = noise_prev(self.scheduler, t, clean_reference_latents).to(prompt_embeds.dtype)
            subject_latents = noise_prev(self.scheduler, t, clean_subject_latents).to(prompt_embeds.dtype)

        # 6. Decode
        video = self.decode_latents(latents)
        video = self.video_processor.postprocess_video(video=video, output_type="pil")
        reference_video = self.video_processor.postprocess_video(video=reference_video, output_type="pil")
        subject_image = self.video_processor.postprocess_video(video=subject_image, output_type="pil")

        self.maybe_free_model_hooks()

        return video, reference_video, subject_image
