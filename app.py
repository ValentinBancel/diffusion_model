"""
Application Gradio pour génération d'images avec Stable Diffusion
Optimisée pour Apple Silicon M2 Pro
"""

import gradio as gr
from generator import ImageGenerator
from typing import Optional
import torch


def create_interface():
    """
    Crée et configure l'interface Gradio
    """

    # Initialisation du générateur (lazy loading)
    generator = ImageGenerator(
        model_id="stabilityai/stable-diffusion-2-1",
        use_float16=True
    )

    def generate_image(
        prompt: str,
        negative_prompt: str,
        steps: int,
        guidance: float,
        width: int,
        height: int,
        seed: Optional[int]
    ):
        """
        Fonction de génération appelée par Gradio
        """
        if not prompt.strip():
            return None, "⚠️  Veuillez entrer un prompt"

        try:
            # Première génération déclenche le chargement du modèle
            images = generator.generate(
                prompt=prompt,
                negative_prompt=negative_prompt if negative_prompt.strip() else None,
                num_inference_steps=steps,
                guidance_scale=guidance,
                width=width,
                height=height,
                seed=seed if seed > 0 else None
            )

            status = f"✅ Image générée | Device: {generator.device} | Steps: {steps}"
            return images[0], status

        except Exception as e:
            error_msg = f"❌ Erreur: {str(e)}"
            return None, error_msg

    def clear_memory():
        """
        Nettoie la mémoire GPU/MPS
        """
        generator.clear_cache()
        return "🧹 Mémoire nettoyée"

    # Construction de l'interface
    with gr.Blocks(
        title="🎨 Photo Gen - M2 Optimized",
        theme=gr.themes.Soft()
    ) as demo:

        gr.Markdown(
            """
            # 🎨 Photo Gen - Générateur d'Images IA
            ### Optimisé pour Apple Silicon M2 Pro

            Génération d'images par Stable Diffusion avec accélération MPS.
            """
        )

        # Vérification du device
        device_info = "🖥️  MPS activé" if torch.backends.mps.is_available() else "⚠️  MPS non disponible (CPU)"
        gr.Markdown(f"**Status:** {device_info}")

        with gr.Row():
            with gr.Column(scale=1):
                # Inputs
                prompt_input = gr.Textbox(
                    label="📝 Prompt",
                    placeholder="Décrivez l'image que vous souhaitez générer...",
                    lines=3
                )

                negative_prompt_input = gr.Textbox(
                    label="🚫 Negative Prompt (optionnel)",
                    placeholder="Éléments à éviter (ex: blurry, low quality, deformed...)",
                    lines=2
                )

                with gr.Accordion("⚙️ Paramètres Avancés", open=False):
                    steps_slider = gr.Slider(
                        minimum=10,
                        maximum=50,
                        value=25,
                        step=1,
                        label="Étapes de diffusion"
                    )

                    guidance_slider = gr.Slider(
                        minimum=1.0,
                        maximum=20.0,
                        value=7.5,
                        step=0.5,
                        label="Guidance Scale"
                    )

                    with gr.Row():
                        width_slider = gr.Slider(
                            minimum=256,
                            maximum=768,
                            value=512,
                            step=64,
                            label="Largeur"
                        )

                        height_slider = gr.Slider(
                            minimum=256,
                            maximum=768,
                            value=512,
                            step=64,
                            label="Hauteur"
                        )

                    seed_input = gr.Number(
                        label="Seed (0 = aléatoire)",
                        value=0,
                        precision=0
                    )

                # Boutons
                with gr.Row():
                    generate_btn = gr.Button("🎨 Générer", variant="primary", scale=2)
                    clear_btn = gr.Button("🧹 Nettoyer Mémoire", scale=1)

            with gr.Column(scale=1):
                # Outputs
                output_image = gr.Image(
                    label="Image Générée",
                    type="pil",
                    show_label=True
                )

                status_output = gr.Textbox(
                    label="Status",
                    interactive=False
                )

        # Exemples
        gr.Examples(
            examples=[
                [
                    "A majestic lion in a mystical forest, golden hour lighting, photorealistic, 8k",
                    "blurry, low quality, cartoon",
                    25,
                    7.5
                ],
                [
                    "Cyberpunk city at night, neon lights, flying cars, highly detailed",
                    "daytime, blurry, low resolution",
                    30,
                    8.0
                ],
                [
                    "Serene Japanese garden with cherry blossoms, koi pond, peaceful atmosphere",
                    "people, buildings, modern",
                    25,
                    7.5
                ]
            ],
            inputs=[prompt_input, negative_prompt_input, steps_slider, guidance_slider],
            label="💡 Exemples de Prompts"
        )

        # Connexions des événements
        generate_btn.click(
            fn=generate_image,
            inputs=[
                prompt_input,
                negative_prompt_input,
                steps_slider,
                guidance_slider,
                width_slider,
                height_slider,
                seed_input
            ],
            outputs=[output_image, status_output]
        )

        clear_btn.click(
            fn=clear_memory,
            outputs=status_output
        )

        gr.Markdown(
            """
            ---
            ### 💡 Conseils d'utilisation
            - **Prompts détaillés** donnent de meilleurs résultats
            - **Steps 20-30** : Bon compromis qualité/vitesse sur M2
            - **Guidance 7-10** : Recommandé pour images cohérentes
            - Utilisez le **negative prompt** pour éviter défauts courants
            """
        )

    return demo


if __name__ == "__main__":
    print("🚀 Démarrage de Photo Gen...")
    print("⏳ Le premier chargement peut prendre quelques minutes...")

    # Lancement de l'interface
    demo = create_interface()
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        inbrowser=True
    )
