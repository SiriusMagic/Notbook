# Notbook

Laboratorio de investigación en redes neuronales, medido contra la industria. `laboratorio-neuronal/` (16 cuadernos: 01-09 por tema, 10-11 competencias en GPU, 12 guía, 13 correr lo pendiente en GPU, 14 router + mini-expertos LoRA, 15 dispersión dinámica (RNRA-v0 retirada; queda el banco con SET, RigL y poda), 16 RNRA-M superred con memoria portátil), `laboratorio/` (piezas en `.py` con pruebas, el banco de evaluación en `laboratorio/banco/`, con sus informes en `laboratorio/banco/informes/`, y `laboratorio/rnra/` con el banco de dispersión dinámica del cuaderno 15 y la superred con memoria portátil del 16), `RECOMENDACIONES.md` (qué usar en cada campo) y `vulkan/` (portal Wi-Fi). Repo privado.

Al medir algo nuevo: datos de prueba que la red nunca vio, varias semillas, comparar con la industria y con la red estándar de su mejor tamaño; el informe va en `laboratorio/banco/informes/` y el resumen en `README.md` y `RECOMENDACIONES.md`.

## Comandos

```bash
pip install nbformat
python .github/scripts/check_notebooks.py   # formato, sintaxis, llaves y resultados guardados
pip install -r laboratorio-neuronal/requirements.txt   # todas las librerías (pesado)
pip install -r laboratorio/requirements.txt && pytest   # pruebas de laboratorio/ (torch opcional)
python -m laboratorio.banco --todo --semillas 5          # banco de evaluación (~5 min en CPU) → resultados/informe.md
python -m laboratorio.banco --reales --guardar modelos     # con MNIST, CIFAR-10, reseñas… de Hugging Face (parada temprana activada)
python -m laboratorio.banco --competencia --rapido          # piezas contra CNN, TextCNN, Transformer, CNN 1D y LSTM (mejor con GPU)
python -m laboratorio.banco --tokenizadores                 # cuaderno 01: sílabas contra BPE, Unigram y GPT-4o
python -m laboratorio.banco --segmentadores                 # cuaderno 01: segmentadores de sílabas
python -m laboratorio.banco --correccion                    # cuaderno 01: corrección ortográfica (tu GNN)
python -m laboratorio.banco --siguiente_palabra               # cuaderno 01: agente PPO contra la red supervisada
python -m laboratorio.banco --difusion                       # cuaderno 01: difusión de texto contra MDLM y un GPT pequeño (mejor con GPU)
python -m laboratorio.banco --clasicos                      # cuaderno 03: Random Forest, Gradient Boosting, SVM… contra la red
python -m laboratorio.banco --video                         # cuaderno 04: interpolación de video contra U-Net
python -m laboratorio.banco --refuerzo                      # cuaderno 06: entornos de refuerzo (necesita stable-baselines3)
python -m laboratorio.banco --generativos07                 # cuaderno 07: D-ReG y HCMG
python -m laboratorio.rnra --todo --semillas 10               # cuaderno 15: MLP fijos, poda por magnitud, crecimiento programado, SET y RigL (--rapido para probar)
python -m laboratorio.rnra.experimentos_m --semillas 5 --pasos 400   # cuaderno 16: RNRA-M, reducir y expandir con memoria portátil
```

## Reglas del dueño (aplican a todo cambio)

- **Librerías**: si una dependencia está abandonada, sin mantenimiento, obsoleta o tiene una alternativa claramente más actual o potente, reemplázala sin pedir permiso. Explica el cambio y el motivo en el PR.
- **Quitar lo que no se usa**: archivos y dependencias que ningún código importa se eliminan. Menos código = menos superficie de ataque.
- **Nunca subir secretos**: ni llaves de API, ni contraseñas, ni archivos `.env`. Usa variables de entorno y `.env.example`.
- **Todo por pull request** hacia `main`, con las pruebas en verde antes de fusionar.
- **Probar antes de subir**: ejecuta las pruebas del repo; si cambia la interfaz, pruébala en un navegador.
- **Idioma**: README, PRs y comentarios para el usuario en español, claros y sin jerga.
- **Dependencias**: no hay Dependabot (se quitó porque daba problemas). Las versiones se suben a mano y solo cuando hace falta.
- **Cuadernos**: guárdalos sin resultados; usa `torch.load(..., weights_only=True)`; nada de llaves en celdas (usa los Secretos de Colab).
- Al añadir una librería nueva a un cuaderno, agrégala también a `laboratorio-neuronal/requirements.txt` (sirve para instalar todo de una vez).
