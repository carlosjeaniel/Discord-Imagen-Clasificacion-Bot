import discord
from discord.ext import commands
import os
import uuid
import numpy as np
from PIL import Image
import tensorflow as tf

intents = discord.Intents.default()
intents.message_content = True

bot = commands.Bot(command_prefix="!", intents=intents)

# Cargar modelo
modelo = tf.keras.applications.MobileNetV2(weights="imagenet")

@bot.event
async def on_ready():
    print(f'Conectado como {bot.user}')

@bot.command()
async def analizar(ctx):
    if not ctx.message.attachments:
        await ctx.send("❌ Debes enviar una imagen.")
        return

    attachment = ctx.message.attachments[0]

    if not attachment.filename.lower().endswith((".png", ".jpg", ".jpeg")):
        await ctx.send("❌ Formato no válido. Usa PNG o JPG.")
        return

    try:
        # Crear carpeta
        os.makedirs("imagenes", exist_ok=True)

        # Nombre único
        nombre = f"{uuid.uuid4()}_{attachment.filename}"
        ruta = f"imagenes/{nombre}"

        # Guardar imagen
        await attachment.save(ruta)

        # Procesar imagen
        img = Image.open(ruta).convert("RGB").resize((224, 224))
        img_array = np.array(img)
        img_array = np.expand_dims(img_array, axis=0)

        img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)

        # Predicción
        predicciones = modelo.predict(img_array)

        resultados = tf.keras.applications.mobilenet_v2.decode_predictions(predicciones, top=1)

        objeto = resultados[0][0][1]
        confianza = resultados[0][0][2]

        # 🧠 Caso: baja confianza
        if confianza < 0.5:
            await ctx.send("🤔 No estoy seguro de lo que hay en la imagen.")
        else:
            await ctx.send(f"🧠 Creo que es: **{objeto}** ({confianza*100:.2f}%)")

    except Exception as e:
        print(e)
        await ctx.send("⚠️ Ocurrió un error al procesar la imagen.")

bot.run('TU_TOKEN_AQUI')