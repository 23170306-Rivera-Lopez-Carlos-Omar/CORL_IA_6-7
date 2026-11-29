import subprocess
from pathlib import Path    
import cv2
import imageio_ffmpeg
import numpy as np
import scipy.io.wavfile
import torch
from PIL import Image
import gradio as gr
from diffusers import (
    ControlNetModel,
    StableDiffusionControlNetImg2ImgPipeline,
    UniPCMultistepScheduler,
)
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
# ==============================================================================
# CONFIGURACIÓN DE HARDWARE Y CARPETAS DE TRABAJO
# ==============================================================================
# Detecta automáticamente si existe una GPU NVIDIA compatible con CUDA para
# ejecutar los modelos en precisión media (float16) y acelerar la inferencia.
DISPOSITIVO_EJECUCION = "cuda" if torch.cuda.is_available() else "cpu"
TIPO_DATO_TENSOR = torch.float16 if DISPOSITIVO_EJECUCION == "cuda" else torch.float32

CARPETA_ENTRADA = Path.home() / "Desktop" / "Portarretrato_Entrada"
CARPETA_SALIDA = Path.home() / "Desktop" / "Portarretrato_IA_Salida"
CARPETA_ENTRADA.mkdir(parents=True, exist_ok=True)
CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)

print(f"Iniciando todos los modelos locales en: {DISPOSITIVO_EJECUCION.upper()}...")


# ==============================================================================
# BLOQUE 1: MODELO DE TRANSFERENCIA DE ESTILO ARTÍSTICO
# Modelos: ControlNet Canny (lllyasviel/sd-controlnet-canny)
#          + Stable Diffusion Anime (dreamlike-art/dreamlike-anime-1.0)
# Dónde se usa: En imágenes y fotogramas de video cuando se elige un estilo.
# Por qué: ControlNet extrae los bordes estructurales (Canny) para no deformar
#          rostros ni objetos, mientras Dreamlike Anime pinta la escena con el
#          estilo artístico seleccionado usando pocos pasos (UniPC Scheduler).
# ==============================================================================
modelo_controlnet_bordes = ControlNetModel.from_pretrained(
    "lllyasviel/sd-controlnet-canny",
    torch_dtype=TIPO_DATO_TENSOR,
)

pipeline_transferencia_estilo = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
    "dreamlike-art/dreamlike-anime-1.0",
    controlnet=modelo_controlnet_bordes,
    torch_dtype=TIPO_DATO_TENSOR,
    safety_checker=None,
).to(DISPOSITIVO_EJECUCION)

pipeline_transferencia_estilo.scheduler = UniPCMultistepScheduler.from_config(
    pipeline_transferencia_estilo.scheduler.config
)
if DISPOSITIVO_EJECUCION == "cuda":
    pipeline_transferencia_estilo.enable_attention_slicing()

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


def extraer_mapa_bordes_canny(imagen_pil: Image.Image, umbral_inferior: int) -> Image.Image:
    """Detecta los contornos principales de la imagen para guiar a ControlNet."""
    matriz_pixeles = np.array(imagen_pil)
    imagen_suavizada = cv2.GaussianBlur(matriz_pixeles, (5, 5), 0)
    mapa_bordes = cv2.Canny(imagen_suavizada, umbral_inferior, umbral_inferior * 2)
    mapa_bordes_rgb = np.stack([mapa_bordes] * 3, axis=-1)
    return Image.fromarray(mapa_bordes_rgb)


def aplicar_estilo_artistico_controlnet(
    imagen_pil: Image.Image,
    nombre_estilo: str,
    pasos_inferencia: int = 20,
    semilla_aleatoria: int = 42,
) -> Image.Image:
    """Transforma una imagen o fotograma al estilo artístico elegido sin perder su estructura."""
    configuracion_estilo = CONFIGURACIONES_ESTILOS[nombre_estilo]
    ancho_original, alto_original = imagen_pil.size

    factor_escala = min(512 / max(ancho_original, alto_original), 1.0)
    ancho_ajustado = max(64, int((ancho_original * factor_escala) // 64 * 64))
    alto_ajustado = max(64, int((alto_original * factor_escala) // 64 * 64))

    imagen_preparada = imagen_pil.resize(
        (ancho_ajustado, alto_ajustado), Image.Resampling.LANCZOS
    ).convert("RGB")

    mapa_canny = extraer_mapa_bordes_canny(
        imagen_preparada, umbral_inferior=configuracion_estilo["umbral_canny"]
    )
    generador_ruido = torch.Generator(device=DISPOSITIVO_EJECUCION).manual_seed(semilla_aleatoria)

    resultado_difusion = pipeline_transferencia_estilo(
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


# ==============================================================================
# BLOQUE 2: MODELO DE SUPER-RESOLUCIÓN NEURONAL (RESTAURACIÓN DE CALIDAD)
# Modelo: Swin2SR (caidas/swin2SR-classical-sr-x2-64)
# Dónde se usa: Cuando el usuario selecciona "Mejora de Calidad (Swin2SR)".
# Por qué: Utiliza arquitectura Swin Transformer para duplicar la resolución (x2)
#          y reconstruir texturas nítidas sin alterar los colores ni convertirla
#          en dibujo.
# ==============================================================================
procesador_super_resolucion = Swin2SRImageProcessor.from_pretrained(
    "caidas/swin2SR-classical-sr-x2-64"
)
modelo_super_resolucion = Swin2SRForImageSuperResolution.from_pretrained(
    "caidas/swin2SR-classical-sr-x2-64"
).to(DISPOSITIVO_EJECUCION)
modelo_super_resolucion.eval()


def mejorar_resolucion_swin2sr(imagen_pil: Image.Image) -> Image.Image:
    """Aumenta la nitidez y resolución x2 usando la red neuronal Swin2SR."""
    ancho_original, alto_original = imagen_pil.size
    factor_escala = min(512 / max(ancho_original, alto_original), 1.0)
    imagen_preparada = imagen_pil.resize(
        (int(ancho_original * factor_escala), int(alto_original * factor_escala)),
        Image.Resampling.LANCZOS,
    ).convert("RGB")

    tensores_entrada = procesador_super_resolucion(imagen_preparada, return_tensors="pt").to(
        DISPOSITIVO_EJECUCION
    )
    with torch.no_grad():
        salida_modelo = modelo_super_resolucion(**tensores_entrada)

    tensor_reconstruido = salida_modelo.reconstruction.data.squeeze().float().cpu().clamp_(0, 1)
    matriz_rgb = (tensor_reconstruido.permute(1, 2, 0).numpy() * 255.0).round().astype("uint8")
    return Image.fromarray(matriz_rgb)


# ==============================================================================
# BLOQUE 3: MODELOS DE VISIÓN Y TRADUCCIÓN NEURONAL (SUBTITULADO AUTOMÁTICO)
# Modelos: BLIP-Large (Salesforce/blip-image-captioning-large)
#          + MarianMT EN->ES (Helsinki-NLP/opus-mt-en-es)
# Dónde se usa: Al analizar cada fotografía o dos fotogramas clave de cada video.
# Por qué: BLIP-Large interpreta visualmente la escena en inglés con gran
#          precisión y MarianMT la traduce localmente al español fluido sin
#          depender de conexión a Internet ni LLMs pesados.
# ==============================================================================
procesador_vision_blip = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
modelo_vision_blip = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-large",
    torch_dtype=TIPO_DATO_TENSOR,
).to(DISPOSITIVO_EJECUCION)
modelo_vision_blip.eval()

tokenizador_traduccion_es = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-es")
modelo_traduccion_es = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-en-es").to(
    DISPOSITIVO_EJECUCION
)
modelo_traduccion_es.eval()


def generar_descripcion_espanol(imagen_pil: Image.Image) -> str:
    """Analiza una imagen con BLIP-Large y traduce su descripción al español con MarianMT."""
    imagen_rgb = imagen_pil.convert("RGB")
    entradas_vision = procesador_vision_blip(
        images=imagen_rgb,
        text="a detailed photograph showing",
        return_tensors="pt",
    ).to(DISPOSITIVO_EJECUCION, TIPO_DATO_TENSOR)

    with torch.no_grad():
        tokens_generados_en = modelo_vision_blip.generate(
            **entradas_vision,
            max_new_tokens=80,
            min_length=25,
            num_beams=4,
            repetition_penalty=1.3,
        )

    descripcion_ingles = procesador_vision_blip.decode(
        tokens_generados_en[0], skip_special_tokens=True
    )
    descripcion_ingles = (
        descripcion_ingles.replace("a detailed photograph showing", "").strip().capitalize()
    )

    entradas_traduccion = tokenizador_traduccion_es(
        descripcion_ingles, return_tensors="pt", padding=True
    ).to(DISPOSITIVO_EJECUCION)
    with torch.no_grad():
        tokens_traducidos_es = modelo_traduccion_es.generate(
            **entradas_traduccion, max_new_tokens=100
        )

    return tokenizador_traduccion_es.decode(tokens_traducidos_es[0], skip_special_tokens=True)


# ==============================================================================
# BLOQUE 4: MODELO DE SÍNTESIS DE VOZ EN ESPAÑOL (NARRADOR OFFLINE)
# Modelo: Meta MMS-TTS Español (facebook/mms-tts-spa)
# Dónde se usa: Para convertir en audio (.wav) cada descripción generada.
# Por qué: Es un modelo VITS entrenado nativamente en español que sintetiza voz
#          natural en milisegundos y nos permite medir la duración exacta del
#          audio para sincronizar el tiempo de cada diapositiva y bucle de video.
# ==============================================================================
tokenizador_voz_tts = AutoTokenizer.from_pretrained("facebook/mms-tts-spa")
modelo_voz_tts = VitsModel.from_pretrained("facebook/mms-tts-spa").to(DISPOSITIVO_EJECUCION)
modelo_voz_tts.eval()


def sintetizar_narracion_wav(texto_espanol: str, prefijo_archivo: str) -> tuple[str, float]:
    """Convierte texto en español a un archivo .wav y devuelve (ruta_wav, duracion_segundos)."""
    texto_normalizado = texto_espanol.lower()
    entradas_texto = tokenizador_voz_tts(texto_normalizado, return_tensors="pt").to(
        DISPOSITIVO_EJECUCION
    )

    with torch.no_grad():
        onda_audio = modelo_voz_tts(**entradas_texto).waveform

    arreglo_audio = onda_audio.squeeze().cpu().numpy()
    frecuencia_muestreo = modelo_voz_tts.config.sampling_rate
    duracion_segundos = float(len(arreglo_audio) / frecuencia_muestreo)

    ruta_salida_wav = str(CARPETA_SALIDA / f"{prefijo_archivo}_narrador.wav")
    scipy.io.wavfile.write(ruta_salida_wav, rate=frecuencia_muestreo, data=arreglo_audio)
    return ruta_salida_wav, duracion_segundos

# ==============================================================================
# BLOQUE 5: ORQUESTADOR MULTIMEDIA (PROCESAMIENTO POR LOTES DE FOTOS Y VIDEOS)
# ==============================================================================
def procesar_lote_multimedia(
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
            f"No se encontraron fotos ni videos. Colócalos en {CARPETA_ENTRADA} o súbelos manualmente."
        )

    lista_diapositivas = list(cola_diapositivas_actual) if acumular_con_anteriores else []
    desplazamiento_indice = len(lista_diapositivas) // 2
    ejecutable_ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    for indice_lote, ruta_archivo in enumerate(archivos_a_procesar):
        numero_elemento = desplazamiento_indice + indice_lote + 1
        extension_archivo = ruta_archivo.suffix.lower()
        prefijo_nombre = f"{numero_elemento:02d}_{ruta_archivo.stem}"

        if modo_estilo_seleccionado == "Variado Automático (Todos los estilos)":
            estilo_asignado = LISTA_ESTILOS_VARIADOS[indice_lote % len(LISTA_ESTILOS_VARIADOS)]
        else:
            estilo_asignado = modo_estilo_seleccionado

        # --- PROCESAMIENTO DE FOTOGRAFÍAS ---
        if extension_archivo in extensiones_imagen:
            imagen_original = Image.open(ruta_archivo).convert("RGB")

            if estilo_asignado == "Mejora de Calidad (Swin2SR)":
                imagen_transformada = mejorar_resolucion_swin2sr(imagen_original)
            else:
                imagen_transformada = aplicar_estilo_artistico_controlnet(
                    imagen_original, estilo_asignado, pasos_inferencia=20, semilla_aleatoria=42
                )

            ruta_foto_original = str(CARPETA_SALIDA / f"{prefijo_nombre}_orig.png")
            ruta_foto_modificada = str(CARPETA_SALIDA / f"{prefijo_nombre}_proc.png")
            imagen_original.save(ruta_foto_original)
            imagen_transformada.save(ruta_foto_modificada)

            descripcion_original = generar_descripcion_espanol(imagen_original)
            ruta_audio_original, duracion_audio_original = sintetizar_narracion_wav(
                descripcion_original, f"{prefijo_nombre}_orig"
            )

            descripcion_modificada = f"Versión transformada con {estilo_asignado}: {descripcion_original}"
            ruta_audio_modificada, duracion_audio_modificada = sintetizar_narracion_wav(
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

            descripciones_muestras = []
            for posicion_frame in [int(total_fotogramas * 0.2), int(total_fotogramas * 0.6)]:
                captura_video.set(cv2.CAP_PROP_POS_FRAMES, max(0, posicion_frame))
                lectura_exitosa, fotograma_muestra = captura_video.read()
                if lectura_exitosa:
                    fotograma_pil = Image.fromarray(
                        cv2.cvtColor(fotograma_muestra, cv2.COLOR_BGR2RGB)
                    )
                    descripciones_muestras.append(generar_descripcion_espanol(fotograma_pil))

            if len(descripciones_muestras) >= 2:
                descripcion_video_original = (
                    f"{descripciones_muestras[0]} Posteriormente, {descripciones_muestras[-1].lower()}"
                )
            elif descripciones_muestras:
                descripcion_video_original = descripciones_muestras[0]
            else:
                descripcion_video_original = "Escena en movimiento"

            ruta_audio_original, duracion_audio_original = sintetizar_narracion_wav(
                descripcion_video_original, f"{prefijo_nombre}_orig"
            )
            descripcion_video_modificada = (
                f"Video transformado con {estilo_asignado}: {descripcion_video_original}"
            )
            ruta_audio_modificada, duracion_audio_modificada = sintetizar_narracion_wav(
                descripcion_video_modificada, f"{prefijo_nombre}_proc"
            )

            captura_video.set(cv2.CAP_PROP_POS_FRAMES, 0)
            intervalo_muestreo = max(1, round(fps_originales / 10.0))
            fps_salida = fps_originales / intervalo_muestreo
            limite_fotogramas_clip = int(10 * 6)

            ruta_video_temporal = str(CARPETA_SALIDA / f"{prefijo_nombre}_temp.mp4")
            ruta_video_original_h264 = str(CARPETA_SALIDA / f"{prefijo_nombre}_original.mp4")
            ruta_video_modificado_h264 = str(CARPETA_SALIDA / f"{prefijo_nombre}_mejorado.mp4")

            escritor_video = None
            indice_fotograma_actual = 0
            fotogramas_procesados = 0

            while True:
                lectura_exitosa, fotograma_bgr = captura_video.read()
                if not lectura_exitosa or fotogramas_procesados >= limite_fotogramas_clip:
                    break

                if indice_fotograma_actual % intervalo_muestreo == 0:
                    fotograma_pil = Image.fromarray(cv2.cvtColor(fotograma_bgr, cv2.COLOR_BGR2RGB))

                    if estilo_asignado == "Mejora de Calidad (Swin2SR)":
                        fotograma_transformado_pil = mejorar_resolucion_swin2sr(fotograma_pil)
                    else:
                        fotograma_transformado_pil = aplicar_estilo_artistico_controlnet(
                            fotograma_pil, estilo_asignado, pasos_inferencia=12, semilla_aleatoria=42
                        )

                    fotograma_salida_bgr = cv2.cvtColor(
                        np.array(fotograma_transformado_pil), cv2.COLOR_RGB2BGR
                    )
                    alto_salida, ancho_salida = fotograma_salida_bgr.shape[:2]
                    ancho_par = ancho_salida if ancho_salida % 2 == 0 else ancho_salida - 1
                    alto_par = alto_salida if alto_salida % 2 == 0 else alto_salida - 1
                    fotograma_salida_bgr = cv2.resize(fotograma_salida_bgr, (ancho_par, alto_par))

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

                # Codificación H.264 + bucle continuo sincronizado con la narración (Video Original)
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

                # Codificación H.264 + bucle continuo sincronizado con la narración (Video Modificado)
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


# ==============================================================================
# BLOQUE 6: INTERFAZ WEB INTERACTIVA EN GRADIO Y MODO PRESENTACIÓN
# ==============================================================================
JS_MANTENER_PANTALLA_COMPLETA = """
(pantalla_completa_activa) => {
    if (pantalla_completa_activa && !document.fullscreenElement) {
        const contenedor = document.getElementById("contenedor-presentacion") || document.documentElement;
        if (contenedor.requestFullscreen) {
            contenedor.requestFullscreen().catch(() => {});
        }
    }
    return [pantalla_completa_activa];
}
"""

with gr.Blocks(title="Portarretrato Digital IA Offline", elem_id="contenedor-presentacion") as aplicacion_gradio:
    encabezado_principal = gr.Markdown(
        f"""
        # Portarretrato Digital Inteligente (Secuencia Original → Transformada IA)
        **Modelos:** ControlNet Canny + Dreamlike Anime | Swin2SR | BLIP-Large + MarianMT | Meta MMS-TTS Español
        *Ejecutándose en **`{DISPOSITIVO_EJECUCION.upper()}`** | Carpeta de entrada: `{CARPETA_ENTRADA}` | Salida: `{CARPETA_SALIDA}`*
        """
    )

    estado_lista_diapositivas = gr.State([])
    estado_indice_diapositiva = gr.State(0)
    estado_pantalla_completa = gr.State(False)

    with gr.Row():
        with gr.Column(scale=1, visible=True) as panel_configuracion:
            campo_carpeta_entrada = gr.Textbox(
                value=str(CARPETA_ENTRADA),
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
            boton_limpiar_lista = gr.Button("Limpiar lista del portarretrato", variant="stop")
            cuadro_estado_sistema = gr.Textbox(label="Estado del sistema", interactive=False)
            casilla_rotacion_automatica = gr.Checkbox(
                value=True, label="Rotación automática sincronizada con la narración"
            )

        with gr.Column(scale=2) as panel_presentacion:
            etiqueta_fase_actual = gr.Markdown("### Esperando multimedia...")
            visor_fotografia = gr.Image(
                label="Portarretrato Digital",
                visible=True,
                height=540,
            )
            visor_video = gr.Video(
                label="Portarretrato Digital (Video)",
                visible=False,
                height=540,
                autoplay=True,
                loop=True,
            )
            cuadro_narracion_texto = gr.Textbox(
                label="Narración descriptiva en español",
                lines=2,
                interactive=False,
            )
            reproductor_voz_espanol = gr.Audio(label="Voz en Español", autoplay=True)

            with gr.Row():
                boton_siguiente_diapositiva = gr.Button("⏭ Siguiente diapositiva")
                boton_pantalla_completa = gr.Button(
                    "⛶ Modo Presentación (Pantalla Completa)",
                    variant="secondary",
                )

    temporizador_diapositivas = gr.Timer(value=10.0)

    def alternar_modo_presentacion(pantalla_completa_actual: bool):
        nuevo_estado_fullscreen = not pantalla_completa_actual
        etiqueta_boton = (
            "✕ Salir de Modo Presentación"
            if nuevo_estado_fullscreen
            else "⛶ Modo Presentación (Pantalla Completa)"
        )
        return (
            nuevo_estado_fullscreen,
            gr.update(visible=not nuevo_estado_fullscreen),
            gr.update(visible=not nuevo_estado_fullscreen),
            gr.update(value=etiqueta_boton),
        )

    boton_pantalla_completa.click(
        fn=alternar_modo_presentacion,
        inputs=[estado_pantalla_completa],
        outputs=[
            estado_pantalla_completa,
            encabezado_principal,
            panel_configuracion,
            boton_pantalla_completa,
        ],
        js="""
        (pantalla_completa_activa) => {
            const contenedor = document.getElementById("contenedor-presentacion") || document.documentElement;
            if (!pantalla_completa_activa) {
                if (!document.fullscreenElement && contenedor.requestFullscreen) {
                    contenedor.requestFullscreen().catch(() => {});
                }
            } else {
                if (document.fullscreenElement && document.exitFullscreen) {
                    document.exitFullscreen().catch(() => {});
                }
            }
            return [pantalla_completa_activa];
        }
        """,
    )

    def mostrar_siguiente_diapositiva(lista_diapositivas: list, indice_actual: int):
        if not lista_diapositivas:
            return (
                "### Esperando multimedia...",
                gr.update(),
                gr.update(),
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
        tiempo_espera_segundos = max(duracion_audio + 1.5, 5.0)
        encabezado_diapositiva = (
            f"### Diapositiva {indice_valido + 1} de {len(lista_diapositivas)} — **{fase_etiqueta}**"
        )

        if tipo_medio == "imagen":
            return (
                encabezado_diapositiva,
                gr.update(value=ruta_archivo, visible=True),
                gr.update(visible=False, value=None),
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
                descripcion_es,
                ruta_audio,
                indice_siguiente,
                gr.Timer(value=tiempo_espera_segundos),
            )

    boton_procesar_lote.click(
        fn=procesar_lote_multimedia,
        inputs=[
            selector_archivos_manual,
            campo_carpeta_entrada,
            selector_modo_estilo,
            casilla_acumular_lotes,
            estado_lista_diapositivas,
        ],
        outputs=[estado_lista_diapositivas, cuadro_estado_sistema],
    ).then(
        fn=mostrar_siguiente_diapositiva,
        inputs=[estado_lista_diapositivas, estado_indice_diapositiva],
        outputs=[
            etiqueta_fase_actual,
            visor_fotografia,
            visor_video,
            cuadro_narracion_texto,
            reproductor_voz_espanol,
            estado_indice_diapositiva,
            temporizador_diapositivas,
        ],
    )

    boton_siguiente_diapositiva.click(
        fn=mostrar_siguiente_diapositiva,
        inputs=[estado_lista_diapositivas, estado_indice_diapositiva],
        outputs=[
            etiqueta_fase_actual,
            visor_fotografia,
            visor_video,
            cuadro_narracion_texto,
            reproductor_voz_espanol,
            estado_indice_diapositiva,
            temporizador_diapositivas,
        ],
    ).then(
        fn=None,
        inputs=[estado_pantalla_completa],
        outputs=[estado_pantalla_completa],
        js=JS_MANTENER_PANTALLA_COMPLETA,
    )

    boton_limpiar_lista.click(
        fn=lambda: ([], 0, "Lista limpiada. Sube nuevos archivos o colócalos en la carpeta de entrada."),
        outputs=[estado_lista_diapositivas, estado_indice_diapositiva, cuadro_estado_sistema],
    )

    temporizador_diapositivas.tick(
        fn=lambda lista_diapositivas, indice_actual, rotacion_activa: mostrar_siguiente_diapositiva(
            lista_diapositivas, indice_actual
        )
        if rotacion_activa
        else (
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            indice_actual,
            gr.update(),
        ),
        inputs=[
            estado_lista_diapositivas,
            estado_indice_diapositiva,
            casilla_rotacion_automatica,
        ],
        outputs=[
            etiqueta_fase_actual,
            visor_fotografia,
            visor_video,
            cuadro_narracion_texto,
            reproductor_voz_espanol,
            estado_indice_diapositiva,
            temporizador_diapositivas,
        ],
    ).then(
        fn=None,
        inputs=[estado_pantalla_completa],
        outputs=[estado_pantalla_completa],
        js=JS_MANTENER_PANTALLA_COMPLETA,
    )

if __name__ == "__main__":
    aplicacion_gradio.launch(
        inbrowser=True, allowed_paths=[str(CARPETA_SALIDA), str(CARPETA_ENTRADA)]
    )