from argparse import ArgumentParser
from os import makedirs, path
from time import time

from diffusers import CogVideoXDDIMScheduler
from diffusers.utils import export_to_video, load_image, load_video
import torch

from sa_v2v.pipelines.pipeline_cogvideox import SaV2VCogVideoXPipeline
from sa_v2v.utils import seed_everything
from sa_v2v.utils.cogvideox import get_control_schedule, register_control


@torch.no_grad()
def inference(
    pipe, device,
    reference_video, subject_image,
    reference_mask, subject_mask,
    prompt, reference_prompt, subject_prompt,
    negative_prompt,
    num_inference_steps,
    seed,
    width, height, num_frames,
    temporal_schedule, tfg_schedule, control_stop_step,
):
    seed_everything(seed)
    generator = torch.Generator(device=device).manual_seed(seed)

    # Control schedules are defined over the scheduler timesteps, so set them first
    pipe.scheduler.set_timesteps(num_inference_steps, device=device)
    register_control(
        model=pipe,
        timesteps=pipe.scheduler.timesteps,
        control_schedule=get_control_schedule(temporal_schedule, tfg_schedule),
    )

    result, reference, subject = pipe(
        prompt=prompt,
        reference_prompt=reference_prompt,
        subject_prompt=subject_prompt,
        negative_prompt=negative_prompt,
        reference_video=reference_video,
        subject_image=subject_image,
        reference_mask=reference_mask,
        subject_mask=subject_mask,
        num_inference_steps=num_inference_steps,
        control_stop_step=control_stop_step,
        height=height,
        width=width,
        num_frames=num_frames,
        generator=generator,
    )

    # The subject image is repeated over all frames, so return only the first one
    return result[0], reference[0], subject[0][0]


@torch.no_grad()
def main(args):
    # Load inputs
    reference_video = load_video(args.reference_video)
    reference_mask = load_video(args.reference_mask)
    subject_image = load_image(args.subject_image)
    subject_mask = load_image(args.subject_mask)

    # Load model
    model_id_or_path = "THUDM/CogVideoX-5b"
    device = "cuda"

    scheduler = CogVideoXDDIMScheduler.from_pretrained(model_id_or_path, subfolder="scheduler")
    pipe = SaV2VCogVideoXPipeline.from_pretrained(
        model_id_or_path, scheduler=scheduler, torch_dtype=torch.bfloat16
    )

    # Reduce GPU memory usage
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    print(f"{model_id_or_path} running on device: {device}")

    # Run
    t = time()
    result, reference, subject = inference(
        pipe=pipe,
        device=device,
        reference_video=reference_video,
        subject_image=subject_image,
        reference_mask=reference_mask,
        subject_mask=subject_mask,
        prompt=args.prompt,
        reference_prompt=args.reference_prompt,
        subject_prompt=args.subject_prompt,
        negative_prompt=args.negative_prompt,
        num_inference_steps=args.num_inference_steps,
        seed=args.seed,
        width=args.width,
        height=args.height,
        num_frames=args.num_frames,
        temporal_schedule=args.temporal_schedule,
        tfg_schedule=args.tfg_schedule,
        control_stop_step=args.control_stop_step,
    )

    # Save results, named after the reference video
    makedirs(args.output_folder, exist_ok=True)
    exp_name = path.splitext(path.basename(args.reference_video))[0]

    subject.save(path.join(args.output_folder, f"{exp_name}_subj.png"))
    export_to_video(reference, path.join(args.output_folder, f"{exp_name}_ref.mp4"), fps=8)
    export_to_video(result, path.join(args.output_folder, f"{exp_name}_result.mp4"), fps=8)

    print(f"Inference time: {time() - t:.2f}s")
    print(f"Peak memory usage: {torch.cuda.max_memory_reserved() / 1024 ** 3:.2f}GiB")


if __name__ == "__main__":
    parser = ArgumentParser()

    parser.add_argument("--reference_video", "-rv", type=str, required=True)
    parser.add_argument("--subject_image",   "-si", type=str, required=True)

    parser.add_argument("--reference_mask", "-rm", type=str, required=True)
    parser.add_argument("--subject_mask",   "-sm", type=str, required=True)

    parser.add_argument("--prompt",           "-p",  type=str, required=True)
    parser.add_argument("--reference_prompt", "-rp", type=str, default="")
    parser.add_argument("--subject_prompt",   "-sp", type=str, default="")
    parser.add_argument("--negative_prompt",  "-np", type=str, default="ugly, blurry, dark, low res, unrealistic")

    parser.add_argument("--num_inference_steps", "-n", type=int, default=50)
    parser.add_argument("--seed",                "-s", type=int, default=38872)

    parser.add_argument("--width",      "-W", type=int, default=720)
    parser.add_argument("--height",     "-H", type=int, default=480)
    parser.add_argument("--num_frames", "-N", type=int, default=16)

    parser.add_argument("--temporal_schedule", "-ts",   type=float, default=0.3)
    parser.add_argument("--tfg_schedule",      "-tfgs", type=float, default=0.25)
    parser.add_argument("--control_stop_step", "-css",  type=int,   default=25,
                        help="step from which the reference and subject branches are dropped")

    parser.add_argument("--output_folder", "-o", type=str, default="./results")

    args = parser.parse_args()

    # Injection needs the reference and subject branches, so they can only be dropped after it ends
    control_end_step = round(args.num_inference_steps * max(args.temporal_schedule, args.tfg_schedule))
    if args.control_stop_step < control_end_step:
        parser.error(f"--control_stop_step must be at least {control_end_step} with the current schedules")

    main(args)
