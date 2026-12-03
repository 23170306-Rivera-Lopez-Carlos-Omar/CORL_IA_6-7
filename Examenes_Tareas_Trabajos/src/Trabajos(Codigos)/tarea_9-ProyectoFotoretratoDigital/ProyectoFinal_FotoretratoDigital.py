import base64
import html
import subprocess
from pathlib import Path

import cv2
import gradio as gr
import imageio_ffmpeg
import numpy as np
import scipy.io.wavfile
import torch
from diffusers import (
    ControlNetModel,
    StableDiffusionControlNetImg2ImgPipeline,
    UniPCMultistepScheduler,
)
from PIL import Image
from transformers import (
    AutoTokenizer,
    BlipForConditionalGeneration,
    BlipProcessor,
    MarianMTModel,
    MarianTokenizer,
    Swin2SRForImageSuperResolution,
    Swin2SRImageProcessor,
    VitsModel,
)


class PortarretratoDigitalIA:
    """
    Portarretrato Digital Inteligente Offline.
    Integra:
      1. ControlNet Canny + Dreamlike Anime 1.0 (Transferencia de estilo artístico)
      2. Swin2SR (Super-resolución neuronal x2)
      3. BLIP-Large + MarianMT EN->ES (Visión artificial y traducción al español)
      4. Meta MMS-TTS Español (Síntesis de voz offline)
      5. Interfaz web en Gradio con Modo Presentación Pantalla Completa (100vw x 100vh)
    """

    CONFIGURACIONES_ESTILOS = {
        "Anime 2D": {
            "prompt": (
                "masterpiece, best quality, 2d anime illustration, clean black ink lineart, "
                "soft cel shading, natural anime skin tones, detailed anime eyes, studio anime key visual"
            ),
            "prompt_negativo": (
                "photorealistic, photography, 3d render, realistic skin, pores, oversaturated, "
                "neon artifacts, blurry, bad anatomy, deformed face, ugly eyes"
            ),
            "escala_controlnet": 0.75,
            "fuerza_transformacion": 0.65,
            "umbral_canny": 120,
            "escala_guia": 7.0,
        },
        "Studio Ghibli": {
            "prompt": (
                "masterpiece, studio ghibli style, hand drawn anime, soft watercolor shading, "
                "warm natural lighting, clean lineart, 90s anime aesthetic"
            ),
            "prompt_negativo": (
                "photorealistic, photography, 3d render, harsh shadows, oversaturated, "
                "blurry, bad anatomy, deformed face"
            ),
            "escala_controlnet": 0.72,
            "fuerza_transformacion": 0.65,
            "umbral_canny": 120,
            "escala_guia": 7.0,
        },
        "Punk / Cómic": {
            "prompt": (
                "masterpiece, spider-verse comic art style, punk rock zine illustration, "
                "bold ink outlines, halftone dots, high contrast graphic novel art"
            ),
            "prompt_negativo": (
                "photorealistic, photography, 3d render, soft blurry, low contrast, "
                "bad anatomy, deformed face"
            ),
            "escala_controlnet": 0.80,
            "fuerza_transformacion": 0.68,
            "umbral_canny": 110,
            "escala_guia": 7.5,
        },
        "Pintura al Óleo": {
            "prompt": (
                "masterpiece, classic oil painting on canvas, visible impasto brushstrokes, "
                "rich chiaroscuro lighting, fine art portrait, renaissance color palette"
            ),
            "prompt_negativo": (
                "anime, cartoon, flat shading, photography, digital plastic look, "
                "blurry, bad anatomy, deformed face"
            ),
            "escala_controlnet": 0.75,
            "fuerza_transformacion": 0.62,
            "umbral_canny": 125,
            "escala_guia": 7.0,
        },
    }

    LISTA_ESTILOS_VARIADOS = [
        "Anime 2D",
        "Studio Ghibli",
        "Mejora de Calidad (Swin2SR)",
        "Punk / Cómic",
        "Pintura al Óleo",
    ]

    CSS_PORTARRETRATO = """
    footer { display: none !important; }

    #visor-kiosco-fullscreen {
        position: fixed !important;
        top: 0 !important;
        left: 0 !important;
        width: 100vw !important;
        height: 100vh !important;
        background-color: #000000 !important;
        z-index: 9999 !important;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        overflow: hidden;
        margin: 0 !important;
        padding: 0 !important;
    }

    #visor-kiosco-fullscreen img,
    #visor-kiosco-fullscreen video {
        width: 100vw;
        height: 100vh;
        object-fit: contain;
        background: #000000;
        animation: transicionSuave 0.75s ease-in-out;
    }

    @keyframes transicionSuave {
        from { opacity: 0.2; transform: scale(1.015); }
        to { opacity: 1; transform: scale(1.0); }
    }

    .kiosco-badge-superior {
        position: fixed;
        top: 22px;
        left: 28px;
        background: rgba(15, 15, 20, 0.70);
        backdrop-filter: blur(8px);
        color: #f8fafc;
        padding: 8px 18px;
        border-radius: 999px;
        font-size: 0.95rem;
        font-weight: 600;
        letter-spacing: 0.4px;
        border: 1px solid rgba(255, 255, 255, 0.18);
        z-index: 10001;
        pointer-events: none;
    }

    .kiosco-subtitulo-inferior {
        position: fixed;
        bottom: 34px;
        left: 50%;
        transform: translateX(-50%);
        width: 84%;
        max-width: 1120px;
        background: linear-gradient(180deg, rgba(10, 10, 14, 0.75) 0%, rgba(10, 10, 14, 0.92) 100%);
        backdrop-filter: blur(10px);
        color: #ffffff;
        padding: 18px 32px;
        border-radius: 16px;
        font-size: 1.45rem;
        line-height: 1.45;
        text-align: center;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.8);
        border: 1px solid rgba(255, 255, 255, 0.16);
        z-index: 10001;
        pointer-events: none;
    }

    #barra-controles-flotantes {
        position: fixed !important;
        top: 20px !important;
        right: 28px !important;
        z-index: 10002 !important;
        width: auto !important;
        background: rgba(15, 15, 20, 0.70) !important;
        backdrop-filter: blur(8px);
        padding: 6px 10px !important;
        border-radius: 12px !important;
        border: 1px solid rgba(255, 255, 255, 0.18) !important;
        opacity: 0.30;
        transition: opacity 0.3s ease;
    }

    #barra-controles-flotantes:hover {
        opacity: 1;
    }

    .audio-oculto-kiosco {
        position: fixed !important;
        bottom: -250px !important;
        opacity: 0 !important;
        pointer-events: none !important;
    }
    """

    JS_CONTROL_FULLSCREEN = """
    () => {
        if (!window._listenerFullscreenAgregado) {
            window._listenerFullscreenAgregado = true;
            document.addEventListener("fullscreenchange", () => {
                if (!document.fullscreenElement) {
                    const btnSalir = document.getElementById("btn-salir-kiosco-oculto");
                    if (btnSalir) btnSalir.click();
                }
            });
        }
    }
    """

    def __init__(self):
        # ======================================================================
        # CONFIGURACIÓN DE HARDWARE Y CARPETAS DE TRABAJO
        # ======================================================================
        self.dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
        self.tipo_dato_tensor = torch.float16 if self.dispositivo == "cuda" else torch.float32

        self.carpeta_entrada = Path.home() / "Desktop" / "Portarretrato_Entrada"
        self.carpeta_salida = Path.home() / "Desktop" / "Portarretrato_IA_Salida"
        self.carpeta_entrada.mkdir(parents=True, exist_ok=True)
        self.carpeta_salida.mkdir(parents=True, exist_ok=True)

        print(f"Iniciando todos los modelos locales en: {self.dispositivo.upper()}...")

        # ======================================================================
        # BLOQUE 1: MODELO DE TRANSFERENCIA DE ESTILO ARTÍSTICO
        # Modelos: ControlNet Canny + Dreamlike Anime 1.0
        # ======================================================================
        self.modelo_controlnet_bordes = ControlNetModel.from_pretrained(
            "lllyasviel/sd-controlnet-canny",
            torch_dtype=self.tipo_dato_tensor,
        )
        self.pipeline_transferencia_estilo = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
            "dreamlike-art/dreamlike-anime-1.0",
            controlnet=self.modelo_controlnet_bordes,
            torch_dtype=self.tipo_dato_tensor,
            safety_checker=None,
        ).to(self.dispositivo)

        self.pipeline_transferencia_estilo.scheduler = UniPCMultistepScheduler.from_config(
            self.pipeline_transferencia_estilo.scheduler.config
        )
        if self.dispositivo == "cuda":
            self.pipeline_transferencia_estilo.enable_attention_slicing()

        # ======================================================================
        # BLOQUE 2: MODELO DE SUPER-RESOLUCIÓN NEURONAL (Swin2SR)
        # ======================================================================
        self.procesador_super_resolucion = Swin2SRImageProcessor.from_pretrained(
            "caidas/swin2SR-classical-sr-x2-64"
        )
        self.modelo_super_resolucion = Swin2SRForImageSuperResolution.from_pretrained(
            "caidas/swin2SR-classical-sr-x2-64"
        ).to(self.dispositivo)
        self.modelo_super_resolucion.eval()

        # ======================================================================
        # BLOQUE 3: MODELOS DE VISIÓN Y TRADUCCIÓN NEURONAL (BLIP + MarianMT)
        # ======================================================================
        self.procesador_vision_blip = BlipProcessor.from_pretrained(
            "Salesforce/blip-image-captioning-large"
        )
        self.modelo_vision_blip = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-large",
            torch_dtype=self.tipo_dato_tensor,
        ).to(self.dispositivo)
        self.modelo_vision_blip.eval()

        self.tokenizador_traduccion_es = MarianTokenizer.from_pretrained(
            "Helsinki-NLP/opus-mt-en-es"
        )
        self.modelo_traduccion_es = MarianMTModel.from_pretrained(
            "Helsinki-NLP/opus-mt-en-es"
        ).to(self.dispositivo)
        self.modelo_traduccion_es.eval()

        # ======================================================================
        # BLOQUE 4: MODELO DE SÍNTESIS DE VOZ EN ESPAÑOL (Meta MMS-TTS)
        # ======================================================================
        self.tokenizador_voz_tts = AutoTokenizer.from_pretrained("facebook/mms-tts-spa")
        self.modelo_voz_tts = VitsModel.from_pretrained("facebook/mms-tts-spa").to(
            self.dispositivo
        )
        self.modelo_voz_tts.eval()

    # --------------------------------------------------------------------------
    # MÉTODOS DE PROCESAMIENTO DE IMAGEN, VISIÓN Y AUDIO
    # --------------------------------------------------------------------------
    def extraer_mapa_bordes_canny(
        self, imagen_pil: Image.Image, umbral_inferior: int
    ) -> Image.Image:
        """Detecta los contornos principales de la imagen para guiar a ControlNet."""
        matriz_pixeles = np.array(imagen_pil)
        imagen_suavizada = cv2.GaussianBlur(matriz_pixeles, (5, 5), 0)
        mapa_bordes = cv2.Canny(imagen_suavizada, umbral_inferior, umbral_inferior * 2)
        mapa_bordes_rgb = np.stack([mapa_bordes] * 3, axis=-1)
        return Image.fromarray(mapa_bordes_rgb)

    def aplicar_estilo_artistico_controlnet(
        self,
        imagen_pil: Image.Image,
        nombre_estilo: str,
        pasos_inferencia: int = 20,
        semilla_aleatoria: int = 42,
    ) -> Image.Image:
        """Transforma una imagen o fotograma al estilo artístico elegido sin perder su estructura."""
        configuracion_estilo = self.CONFIGURACIONES_ESTILOS[nombre_estilo]
        ancho_original, alto_original = imagen_pil.size

        factor_escala = min(512 / max(ancho_original, alto_original), 1.0)
        ancho_ajustado = max(64, int((ancho_original * factor_escala) // 64 * 64))
        alto_ajustado = max(64, int((alto_original * factor_escala) // 64 * 64))

        imagen_preparada = imagen_pil.resize(
            (ancho_ajustado, alto_ajustado), Image.Resampling.LANCZOS
        ).convert("RGB")

        mapa_canny = self.extraer_mapa_bordes_canny(
            imagen_preparada, umbral_inferior=configuracion_estilo["umbral_canny"]
        )
        generador_ruido = torch.Generator(device=self.dispositivo).manual_seed(semilla_aleatoria)

        resultado_difusion = self.pipeline_transferencia_estilo(
            prompt=configuracion_estilo["prompt"],
            negative_prompt=configuracion_estilo["prompt_negativo"],
            image=imagen_preparada,
            control_image=mapa_canny,
            strength=configuracion_estilo["fuerza_transformacion"],
            controlnet_conditioning_scale=configuracion_estilo["escala_controlnet"],
            num_inference_steps=pasos_inferencia,
            guidance_scale=configuracion_estilo["escala_guia"],
            generator=generador_ruido,
        )
        return resultado_difusion.images[0]

    def mejorar_resolucion_swin2sr(self, imagen_pil: Image.Image) -> Image.Image:
        """Aumenta la nitidez y resolución x2 usando la red neuronal Swin2SR."""
        ancho_original, alto_original = imagen_pil.size
        factor_escala = min(512 / max(ancho_original, alto_original), 1.0)
        imagen_preparada = imagen_pil.resize(
            (int(ancho_original * factor_escala), int(alto_original * factor_escala)),
            Image.Resampling.LANCZOS,
        ).convert("RGB")

        tensores_entrada = self.procesador_super_resolucion(
            imagen_preparada, return_tensors="pt"
        ).to(self.dispositivo)
        with torch.no_grad():
            salida_modelo = self.modelo_super_resolucion(**tensores_entrada)

        tensor_reconstruido = salida_modelo.reconstruction.data.squeeze().float().cpu().clamp_(0, 1)
        matriz_rgb = (tensor_reconstruido.permute(1, 2, 0).numpy() * 255.0).round().astype("uint8")
        return Image.fromarray(matriz_rgb)

    def generar_descripcion_espanol(self, imagen_pil: Image.Image) -> str:
        """Analiza una imagen con BLIP-Large y traduce su descripción al español con MarianMT."""
        imagen_rgb = imagen_pil.convert("RGB")
        entradas_vision = self.procesador_vision_blip(
            images=imagen_rgb,
            text="a detailed photograph showing",
            return_tensors="pt",
        ).to(self.dispositivo, self.tipo_dato_tensor)

        with torch.no_grad():
            tokens_generados_en = self.modelo_vision_blip.generate(
                **entradas_vision,
                max_new_tokens=60,
                min_length=12,
                num_beams=4,
                repetition_penalty=1.4,
            )

        descripcion_ingles = self.procesador_vision_blip.decode(
            tokens_generados_en[0], skip_special_tokens=True
        )
        descripcion_ingles = (
            descripcion_ingles.replace("a detailed photograph showing", "").strip().capitalize()
        )

        entradas_traduccion = self.tokenizador_traduccion_es(
            descripcion_ingles, return_tensors="pt", padding=True
        ).to(self.dispositivo)
        with torch.no_grad():
            tokens_traducidos_es = self.modelo_traduccion_es.generate(
                **entradas_traduccion, max_new_tokens=100
            )

        return self.tokenizador_traduccion_es.decode(
            tokens_traducidos_es[0], skip_special_tokens=True
        )

    def sintetizar_narracion_wav(
        self, texto_espanol: str, prefijo_archivo: str
    ) -> tuple[str, float]:
        """Convierte texto en español a un archivo .wav y devuelve (ruta_wav, duracion_segundos)."""
        texto_normalizado = texto_espanol.lower()
        entradas_texto = self.tokenizador_voz_tts(texto_normalizado, return_tensors="pt").to(
            self.dispositivo
        )

        with torch.no_grad():
            onda_audio = self.modelo_voz_tts(**entradas_texto).waveform

        arreglo_audio = onda_audio.squeeze().cpu().numpy()
        frecuencia_muestreo = self.modelo_voz_tts.config.sampling_rate
        duracion_segundos = float(len(arreglo_audio) / frecuencia_muestreo)

        ruta_salida_wav = str(self.carpeta_salida / f"{prefijo_archivo}_narrador.wav")
        scipy.io.wavfile.write(ruta_salida_wav, rate=frecuencia_muestreo, data=arreglo_audio)
        return ruta_salida_wav, duracion_segundos

    # --------------------------------------------------------------------------
    # BLOQUE 5: ORQUESTADOR MULTIMEDIA (PROCESAMIENTO POR LOTES)
    # --------------------------------------------------------------------------
    def procesar_lote_multimedia(
        self,
        archivos_subidos_manualmente,
        ruta_carpeta_entrada: str,
        modo_estilo_seleccionado: str,
        acumular_con_anteriores: bool,
        cola_diapositivas_actual: list,
    ):
        extensiones_imagen = {".jpg", ".jpeg", ".png", ".webp"}
        extensiones_video = {".mp4", ".avi", ".mov", ".mkv"}
        archivos_a_procesar = []

        if archivos_subidos_manualmente:
            archivos_a_procesar = [
                Path(ruta_temporal)
                for ruta_temporal in archivos_subidos_manualmente
                if Path(ruta_temporal).suffix.lower() in extensiones_imagen | extensiones_video
            ]
        elif ruta_carpeta_entrada.strip():
            directorio_origen = Path(ruta_carpeta_entrada.strip())
            if directorio_origen.exists():
                archivos_a_procesar = sorted(
                    [
                        archivo
                        for archivo in directorio_origen.iterdir()
                        if archivo.suffix.lower() in extensiones_imagen | extensiones_video
                    ]
                )

        if not archivos_a_procesar:
            raise gr.Error(
                f"No se encontraron fotos ni videos. Colócalos en {self.carpeta_entrada} o súbelos manualmente."
            )

        lista_diapositivas = list(cola_diapositivas_actual) if acumular_con_anteriores else []
        desplazamiento_indice = len(lista_diapositivas) // 2
        ejecutable_ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

        for indice_lote, ruta_archivo in enumerate(archivos_a_procesar):
            numero_elemento = desplazamiento_indice + indice_lote + 1
            extension_archivo = ruta_archivo.suffix.lower()
            prefijo_nombre = f"{numero_elemento:02d}_{ruta_archivo.stem}"

            if modo_estilo_seleccionado == "Variado Automático (Todos los estilos)":
                estilo_asignado = self.LISTA_ESTILOS_VARIADOS[
                    indice_lote % len(self.LISTA_ESTILOS_VARIADOS)
                ]
            else:
                estilo_asignado = modo_estilo_seleccionado

            # --- PROCESAMIENTO DE FOTOGRAFÍAS ---
            if extension_archivo in extensiones_imagen:
                imagen_original = Image.open(ruta_archivo).convert("RGB")

                if estilo_asignado == "Mejora de Calidad (Swin2SR)":
                    imagen_transformada = self.mejorar_resolucion_swin2sr(imagen_original)
                else:
                    imagen_transformada = self.aplicar_estilo_artistico_controlnet(
                        imagen_original,
                        estilo_asignado,
                        pasos_inferencia=20,
                        semilla_aleatoria=42,
                    )

                ruta_foto_original = str(self.carpeta_salida / f"{prefijo_nombre}_orig.png")
                ruta_foto_modificada = str(self.carpeta_salida / f"{prefijo_nombre}_proc.png")
                imagen_original.save(ruta_foto_original)
                imagen_transformada.save(ruta_foto_modificada)

                descripcion_original = self.generar_descripcion_espanol(imagen_original)
                ruta_audio_original, duracion_audio_original = self.sintetizar_narracion_wav(
                    descripcion_original, f"{prefijo_nombre}_orig"
                )

                descripcion_modificada = (
                    f"Versión transformada con {estilo_asignado}: {descripcion_original}"
                )
                ruta_audio_modificada, duracion_audio_modificada = self.sintetizar_narracion_wav(
                    descripcion_modificada, f"{prefijo_nombre}_proc"
                )

                lista_diapositivas.append(
                    (
                        "imagen",
                        "ORIGINAL",
                        ruta_foto_original,
                        descripcion_original,
                        ruta_audio_original,
                        duracion_audio_original,
                    )
                )
                lista_diapositivas.append(
                    (
                        "imagen",
                        f"MODIFICADA ({estilo_asignado})",
                        ruta_foto_modificada,
                        descripcion_modificada,
                        ruta_audio_modificada,
                        duracion_audio_modificada,
                    )
                )

            # --- PROCESAMIENTO DE VIDEOS ---
            elif extension_archivo in extensiones_video:
                captura_video = cv2.VideoCapture(str(ruta_archivo))
                total_fotogramas = int(captura_video.get(cv2.CAP_PROP_FRAME_COUNT))
                fps_originales = captura_video.get(cv2.CAP_PROP_FPS) or 24.0

                captura_video.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(total_fotogramas * 0.4)))
                lectura_exitosa, fotograma_muestra = captura_video.read()
                if lectura_exitosa:
                    fotograma_pil = Image.fromarray(
                        cv2.cvtColor(fotograma_muestra, cv2.COLOR_BGR2RGB)
                    )
                    descripcion_video_original = self.generar_descripcion_espanol(fotograma_pil)
                else:
                    descripcion_video_original = "Escena en movimiento"

                ruta_audio_original, duracion_audio_original = self.sintetizar_narracion_wav(
                    descripcion_video_original, f"{prefijo_nombre}_orig"
                )
                descripcion_video_modificada = (
                    f"Video transformado con {estilo_asignado}: {descripcion_video_original}"
                )
                ruta_audio_modificada, duracion_audio_modificada = self.sintetizar_narracion_wav(
                    descripcion_video_modificada, f"{prefijo_nombre}_proc"
                )

                captura_video.set(cv2.CAP_PROP_POS_FRAMES, 0)
                intervalo_muestreo = max(1, round(fps_originales / 10.0))
                fps_salida = fps_originales / intervalo_muestreo
                limite_fotogramas_clip = int(10 * 6)

                ruta_video_temporal = str(self.carpeta_salida / f"{prefijo_nombre}_temp.mp4")
                ruta_video_original_h264 = str(
                    self.carpeta_salida / f"{prefijo_nombre}_original.mp4"
                )
                ruta_video_modificado_h264 = str(
                    self.carpeta_salida / f"{prefijo_nombre}_mejorado.mp4"
                )

                escritor_video = None
                indice_fotograma_actual = 0
                fotogramas_procesados = 0

                while True:
                    lectura_exitosa, fotograma_bgr = captura_video.read()
                    if not lectura_exitosa or fotogramas_procesados >= limite_fotogramas_clip:
                        break

                    if indice_fotograma_actual % intervalo_muestreo == 0:
                        fotograma_pil = Image.fromarray(
                            cv2.cvtColor(fotograma_bgr, cv2.COLOR_BGR2RGB)
                        )

                        if estilo_asignado == "Mejora de Calidad (Swin2SR)":
                            fotograma_transformado_pil = self.mejorar_resolucion_swin2sr(
                                fotograma_pil
                            )
                        else:
                            fotograma_transformado_pil = self.aplicar_estilo_artistico_controlnet(
                                fotograma_pil,
                                estilo_asignado,
                                pasos_inferencia=12,
                                semilla_aleatoria=42,
                            )

                        fotograma_salida_bgr = cv2.cvtColor(
                            np.array(fotograma_transformado_pil), cv2.COLOR_RGB2BGR
                        )
                        alto_salida, ancho_salida = fotograma_salida_bgr.shape[:2]
                        ancho_par = ancho_salida if ancho_salida % 2 == 0 else ancho_salida - 1
                        alto_par = alto_salida if alto_salida % 2 == 0 else alto_salida - 1
                        fotograma_salida_bgr = cv2.resize(
                            fotograma_salida_bgr, (ancho_par, alto_par)
                        )

                        if escritor_video is None:
                            codec_mp4v = cv2.VideoWriter_fourcc(*"mp4v")
                            escritor_video = cv2.VideoWriter(
                                ruta_video_temporal, codec_mp4v, fps_salida, (ancho_par, alto_par)
                            )

                        escritor_video.write(fotograma_salida_bgr)
                        fotogramas_procesados += 1

                    indice_fotograma_actual += 1

                captura_video.release()
                if escritor_video is not None:
                    escritor_video.release()

                    duracion_bucle_original = max(duracion_audio_original + 0.5, 4.0)
                    duracion_bucle_modificado = max(duracion_audio_modificada + 0.5, 4.0)

                    subprocess.run(
                        [
                            ejecutable_ffmpeg,
                            "-y",
                            "-stream_loop", "-1",
                            "-i", str(ruta_archivo),
                            "-t", f"{duracion_bucle_original:.2f}",
                            "-an",
                            "-c:v", "libx264",
                            "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart",
                            ruta_video_original_h264,
                        ],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=True,
                    )

                    subprocess.run(
                        [
                            ejecutable_ffmpeg,
                            "-y",
                            "-stream_loop", "-1",
                            "-i", ruta_video_temporal,
                            "-t", f"{duracion_bucle_modificado:.2f}",
                            "-c:v", "libx264",
                            "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart",
                            ruta_video_modificado_h264,
                        ],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=True,
                    )
                    Path(ruta_video_temporal).unlink(missing_ok=True)

                    lista_diapositivas.append(
                        (
                            "video",
                            "ORIGINAL",
                            ruta_video_original_h264,
                            descripcion_video_original,
                            ruta_audio_original,
                            duracion_audio_original,
                        )
                    )
                    lista_diapositivas.append(
                        (
                            "video",
                            f"MODIFICADO ({estilo_asignado})",
                            ruta_video_modificado_h264,
                            descripcion_video_modificada,
                            ruta_audio_modificada,
                            duracion_audio_modificada,
                        )
                    )

        total_archivos_procesados = len(lista_diapositivas) // 2
        mensaje_estado = (
            f"Listo: {total_archivos_procesados} archivo(s) "
            f"({len(lista_diapositivas)} diapositivas Original -> Modificada)."
        )
        return lista_diapositivas, mensaje_estado

    # --------------------------------------------------------------------------
    # BLOQUE 6: INTERFAZ WEB INTERACTIVA Y VISOR PANTALLA COMPLETA
    # --------------------------------------------------------------------------
    def generar_html_kiosco(
        self,
        tipo_medio: str,
        ruta_archivo: str,
        fase_etiqueta: str,
        descripcion_es: str,
        indice_actual: int,
        total_diapositivas: int,
    ) -> str:
        """Construye el HTML de pantalla completa con la foto/video y la narración flotante."""
        texto_seguro = html.escape(descripcion_es)
        etiqueta_segura = html.escape(fase_etiqueta)

        if tipo_medio == "imagen":
            datos_b64 = base64.b64encode(Path(ruta_archivo).read_bytes()).decode("ascii")
            contenido_visual = f'<img src="data:image/png;base64,{datos_b64}" alt="Portarretrato IA" />'
        else:
            ruta_url = f"/gradio_api/file={ruta_archivo}"
            contenido_visual = (
                f'<video src="{ruta_url}" autoplay loop muted playsinline></video>'
            )

        return f"""
        <div id="visor-kiosco-fullscreen">
            <div class="kiosco-badge-superior">
                Diapositiva {indice_actual} / {total_diapositivas}  •  {etiqueta_segura}
            </div>
            {contenido_visual}
            <div class="kiosco-subtitulo-inferior">
                {texto_seguro}
            </div>
        </div>
        """

    def mostrar_siguiente_diapositiva(self, lista_diapositivas: list, indice_actual: int):
        if not lista_diapositivas:
            html_vacio = """
            <div id="visor-kiosco-fullscreen">
                <div class="kiosco-subtitulo-inferior">
                    No hay fotos procesadas aún. Presiona ESC para volver y cargar archivos.
                </div>
            </div>
            """
            return (
                "### Esperando multimedia...",
                gr.update(),
                gr.update(),
                html_vacio,
                "Esperando archivos procesados...",
                None,
                0,
                gr.Timer(value=10.0),
            )

        indice_valido = indice_actual % len(lista_diapositivas)
        tipo_medio, fase_etiqueta, ruta_archivo, descripcion_es, ruta_audio, duracion_audio = (
            lista_diapositivas[indice_valido]
        )
        indice_siguiente = (indice_valido + 1) % len(lista_diapositivas)
        tiempo_espera_segundos = max(duracion_audio + 0.6, 4.0)

        encabezado_diapositiva = (
            f"### Diapositiva {indice_valido + 1} de {len(lista_diapositivas)} — **{fase_etiqueta}**"
        )
        html_kiosco = self.generar_html_kiosco(
            tipo_medio=tipo_medio,
            ruta_archivo=ruta_archivo,
            fase_etiqueta=fase_etiqueta,
            descripcion_es=descripcion_es,
            indice_actual=indice_valido + 1,
            total_diapositivas=len(lista_diapositivas),
        )

        if tipo_medio == "imagen":
            return (
                encabezado_diapositiva,
                gr.update(value=ruta_archivo, visible=True),
                gr.update(visible=False, value=None),
                html_kiosco,
                descripcion_es,
                ruta_audio,
                indice_siguiente,
                gr.Timer(value=tiempo_espera_segundos),
            )
        else:
            return (
                encabezado_diapositiva,
                gr.update(visible=False, value=None),
                gr.update(value=ruta_archivo, visible=True),
                html_kiosco,
                descripcion_es,
                ruta_audio,
                indice_siguiente,
                gr.Timer(value=tiempo_espera_segundos),
            )

    def construir_interfaz(self) -> gr.Blocks:
        with gr.Blocks(
            title="Portarretrato Digital IA Offline",
            css=self.CSS_PORTARRETRATO,
            js=self.JS_CONTROL_FULLSCREEN,
        ) as aplicacion_gradio:
            encabezado_principal = gr.Markdown(
                f"""
                # Portarretrato Digital Inteligente (Secuencia Original → Transformada IA)
                **Modelos:** ControlNet Canny + Dreamlike Anime | Swin2SR | BLIP-Large + MarianMT | Meta MMS-TTS Español
                *Ejecutándose en **`{self.dispositivo.upper()}`** | Carpeta de entrada: `{self.carpeta_entrada}` | Salida: `{self.carpeta_salida}`*
                """
            )

            estado_lista_diapositivas = gr.State([])
            estado_indice_diapositiva = gr.State(0)
            estado_pantalla_completa = gr.State(False)

            visor_kiosco_html = gr.HTML(visible=False)

            with gr.Row(visible=False, elem_id="barra-controles-flotantes") as barra_flotante_kiosco:
                boton_siguiente_kiosco = gr.Button("⏭ Siguiente", size="sm")
                boton_salir_kiosco = gr.Button(
                    "✕ Salir", size="sm", elem_id="btn-salir-kiosco-oculto"
                )

            with gr.Row(visible=True) as interfaz_normal:
                with gr.Column(scale=1):
                    campo_carpeta_entrada = gr.Textbox(
                        value=str(self.carpeta_entrada),
                        placeholder="Ruta de carpeta local con fotos y videos",
                        label="1. Carpeta local de entrada (Escritorio)",
                    )
                    selector_archivos_manual = gr.File(
                        file_count="multiple",
                        file_types=["image", "video"],
                        label="O sube fotos y videos manualmente (opcional)",
                    )
                    selector_modo_estilo = gr.Radio(
                        choices=[
                            "Variado Automático (Todos los estilos)",
                            "Anime 2D",
                            "Studio Ghibli",
                            "Punk / Cómic",
                            "Pintura al Óleo",
                            "Mejora de Calidad (Swin2SR)",
                        ],
                        value="Variado Automático (Todos los estilos)",
                        label="2. Estilo / Mejora a aplicar",
                    )
                    casilla_acumular_lotes = gr.Checkbox(
                        value=True,
                        label="Acumular con los archivos ya procesados (para mezclar estilos por tandas)",
                    )
                    boton_procesar_lote = gr.Button(
                        "3. Procesar y Agregar al Portarretrato", variant="primary"
                    )
                    boton_limpiar_lista = gr.Button(
                        "Limpiar lista del portarretrato", variant="stop"
                    )
                    cuadro_estado_sistema = gr.Textbox(label="Estado del sistema", interactive=False)
                    casilla_rotacion_automatica = gr.Checkbox(
                        value=True, label="Rotación automática sincronizada con la narración"
                    )

                with gr.Column(scale=2):
                    etiqueta_fase_actual = gr.Markdown("### Esperando multimedia...")
                    visor_fotografia = gr.Image(
                        label="Vista previa Portarretrato",
                        visible=True,
                        height=500,
                    )
                    visor_video = gr.Video(
                        label="Vista previa Video",
                        visible=False,
                        height=500,
                        autoplay=True,
                        loop=True,
                    )
                    cuadro_narracion_texto = gr.Textbox(
                        label="Narración descriptiva en español",
                        lines=2,
                        interactive=False,
                    )
                    with gr.Row():
                        boton_siguiente_diapositiva = gr.Button("⏭ Siguiente diapositiva")
                        boton_pantalla_completa = gr.Button(
                            "⛶ Iniciar Modo Portarretrato (Pantalla Completa)",
                            variant="primary",
                        )

            reproductor_voz_espanol = gr.Audio(
                label="Voz Narrador en Español",
                autoplay=True,
                loop=False,
            )
            temporizador_diapositivas = gr.Timer(value=10.0)

            def entrar_modo_kiosco():
                return (
                    True,
                    gr.update(visible=False),
                    gr.update(visible=False),
                    gr.update(visible=True),
                    gr.update(visible=True),
                    gr.update(elem_classes=["audio-oculto-kiosco"]),
                )

            def salir_modo_kiosco():
                return (
                    False,
                    gr.update(visible=True),
                    gr.update(visible=True),
                    gr.update(visible=False),
                    gr.update(visible=False),
                    gr.update(elem_classes=[]),
                )

            boton_pantalla_completa.click(
                fn=entrar_modo_kiosco,
                inputs=None,
                outputs=[
                    estado_pantalla_completa,
                    encabezado_principal,
                    interfaz_normal,
                    visor_kiosco_html,
                    barra_flotante_kiosco,
                    reproductor_voz_espanol,
                ],
                js="""
                () => {
                    const elem = document.documentElement;
                    if (!document.fullscreenElement && elem.requestFullscreen) {
                        elem.requestFullscreen().catch(() => {});
                    }
                }
                """,
            )

            boton_salir_kiosco.click(
                fn=salir_modo_kiosco,
                inputs=None,
                outputs=[
                    estado_pantalla_completa,
                    encabezado_principal,
                    interfaz_normal,
                    visor_kiosco_html,
                    barra_flotante_kiosco,
                    reproductor_voz_espanol,
                ],
                js="""
                () => {
                    if (document.fullscreenElement && document.exitFullscreen) {
                        document.exitFullscreen().catch(() => {});
                    }
                }
                """,
            )

            salidas_diapositiva = [
                etiqueta_fase_actual,
                visor_fotografia,
                visor_video,
                visor_kiosco_html,
                cuadro_narracion_texto,
                reproductor_voz_espanol,
                estado_indice_diapositiva,
                temporizador_diapositivas,
            ]

            boton_procesar_lote.click(
                fn=self.procesar_lote_multimedia,
                inputs=[
                    selector_archivos_manual,
                    campo_carpeta_entrada,
                    selector_modo_estilo,
                    casilla_acumular_lotes,
                    estado_lista_diapositivas,
                ],
                outputs=[estado_lista_diapositivas, cuadro_estado_sistema],
            ).then(
                fn=self.mostrar_siguiente_diapositiva,
                inputs=[estado_lista_diapositivas, estado_indice_diapositiva],
                outputs=salidas_diapositiva,
            )

            boton_siguiente_diapositiva.click(
                fn=self.mostrar_siguiente_diapositiva,
                inputs=[estado_lista_diapositivas, estado_indice_diapositiva],
                outputs=salidas_diapositiva,
            )

            boton_siguiente_kiosco.click(
                fn=self.mostrar_siguiente_diapositiva,
                inputs=[estado_lista_diapositivas, estado_indice_diapositiva],
                outputs=salidas_diapositiva,
            )

            boton_limpiar_lista.click(
                fn=lambda: (
                    [],
                    0,
                    "Lista limpiada. Sube nuevos archivos o colócalos en la carpeta de entrada.",
                ),
                outputs=[
                    estado_lista_diapositivas,
                    estado_indice_diapositiva,
                    cuadro_estado_sistema,
                ],
            )

            temporizador_diapositivas.tick(
                fn=lambda lista_diapositivas, indice_actual, rotacion_activa: (
                    self.mostrar_siguiente_diapositiva(lista_diapositivas, indice_actual)
                    if rotacion_activa
                    else (
                        gr.update(),
                        gr.update(),
                        gr.update(),
                        gr.update(),
                        gr.update(),
                        gr.update(),
                        indice_actual,
                        gr.update(),
                    )
                ),
                inputs=[
                    estado_lista_diapositivas,
                    estado_indice_diapositiva,
                    casilla_rotacion_automatica,
                ],
                outputs=salidas_diapositiva,
            )

        return aplicacion_gradio

    def iniciar(self):
        app = self.construir_interfaz()
        app.launch(
            inbrowser=True,
            allowed_paths=[str(self.carpeta_salida), str(self.carpeta_entrada)],
        )


if __name__ == "__main__":
    portarretrato = PortarretratoDigitalIA()
    portarretrato.iniciar()