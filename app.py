import gradio as gr
from pathlib import Path
from typing import Tuple, Optional

from PIL import Image


ASSETS_DIR = Path(__file__).parent / "images"


def _load_demo_image() -> Optional[Image.Image]:
    """
    加载示例图片。

    为了避免在模板仓库中引入体积巨大的模型权重，本示例 WebUI 仅使用
    HuggingFace 模型卡页面截图作为占位图像，用于展示界面交互流程。
    """
    demo_path = ASSETS_DIR / "hf_model_page.png"
    if demo_path.exists():
        try:
            return Image.open(demo_path)
        except Exception:
            return None
    return None


def generate_image(
    prompt: str,
    negative_prompt: str,
    num_steps: int,
    guidance_scale: float,
    seed: int,
    width: int,
    height: int,
) -> Tuple[Optional[Image.Image], str]:
    """
    伪造的推理函数。

    说明：
    - 本函数仅用于演示 animagine-xl-3.0 WebUI 的参数交互与可视化流程；
    - 实际模型加载与推理请参考 README 中基于 Diffusers / Stable Diffusion XL
      管线的配置说明，在本地提供真实的权重与推理代码。
    """
    img = _load_demo_image()
    status_lines = [
        "本示例 WebUI 未内置 animagine-xl-3.0 模型权重，",
        "当前返回的是模型卡页面截图作为占位图像，用于展示交互界面与参数配置流程。",
        "",
        f"提示词（prompt）: {prompt or '（未填写）'}",
        f"反向提示词（negative prompt）: {negative_prompt or '（未填写）'}",
        f"采样步数（num_steps）: {num_steps}",
        f"CFG Scale（guidance_scale）: {guidance_scale}",
        f"随机种子（seed）: {seed}",
        f"分辨率: {width} x {height}",
        "",
        "要启用真实推理，请在本地按照 README 中的步骤下载并加载 animagine-xl-3.0 权重，",
        "并将此函数替换为基于 StableDiffusionXLPipeline 的实际生成逻辑。",
    ]
    status = "\n".join(status_lines)
    return img, status


def build_demo() -> gr.Blocks:
    """构建 animagine-xl-3.0 文本生成图像 WebUI 界面。"""
    with gr.Blocks(title="Animagine XL 3.0 漫画风文本生成图像 WebUI") as demo:
        gr.Markdown(
            """
            # Animagine XL 3.0 漫画风文本生成图像 WebUI

            本界面用于演示基于 **animagine-xl-3.0** 模型的文本生成图像交互流程，
            关注提示词工程、采样参数与可视化结果的组织方式。

            > 说明：本仓库仅提供 WebUI 代码与配置示例，不内置真实模型权重。
            """
        )

        with gr.Row():
            with gr.Column(scale=5):
                prompt = gr.Textbox(
                    label="正向提示词（Prompt）",
                    lines=4,
                    placeholder="例如：黄昏时分的未来都市天际线，动漫渲染风格，体积光，精细细节",
                )
                negative_prompt = gr.Textbox(
                    label="反向提示词（Negative Prompt）",
                    lines=3,
                    placeholder="例如：低清晰度, 模糊, 失真, 伪影, 解剖错误",
                )
                num_steps = gr.Slider(
                    minimum=10,
                    maximum=80,
                    value=30,
                    step=1,
                    label="采样步数（Sampling Steps）",
                )
                guidance_scale = gr.Slider(
                    minimum=1.0,
                    maximum=15.0,
                    value=7.5,
                    step=0.5,
                    label="CFG Scale（Classifier-Free Guidance）",
                )
                seed = gr.Number(
                    value=-1,
                    label="随机种子（Seed，-1 表示随机）",
                    precision=0,
                )
                with gr.Row():
                    width = gr.Slider(
                        minimum=512,
                        maximum=1024,
                        value=1024,
                        step=64,
                        label="图像宽度（Width）",
                    )
                    height = gr.Slider(
                        minimum=512,
                        maximum=1024,
                        value=1024,
                        step=64,
                        label="图像高度（Height）",
                    )

                run_button = gr.Button("生成图像（占位示例）", variant="primary")

            with gr.Column(scale=5):
                result_image = gr.Image(
                    label="生成结果预览（示意）",
                    type="pil",
                    interactive=False,
                )
                status_panel = gr.Markdown(
                    value=(
                        "当前界面处于演示模式，将返回模型卡截图作为占位图像。\n\n"
                        "请根据 README 中的说明，在本地补充 animagine-xl-3.0 的实际推理代码。"
                    )
                )

        run_button.click(
            fn=generate_image,
            inputs=[
                prompt,
                negative_prompt,
                num_steps,
                guidance_scale,
                seed,
                width,
                height,
            ],
            outputs=[result_image, status_panel],
        )

    return demo


def main() -> None:
    demo = build_demo()
    demo.queue().launch()


if __name__ == "__main__":
    main()
