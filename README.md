# 🧠 Reconhecimento Facial com Python (OpenCV + FaceNet)

Sistema de **Reconhecimento Facial em tempo real** utilizando técnicas de **Visão Computacional** e **Deep Learning**, com Python.

O projeto utiliza:

* **OpenCV** para captura de vídeo
* **MTCNN** para detecção de faces
* **FaceNet (InceptionResnetV1)** para extração de características faciais (embeddings)
* **PyTorch** para execução dos modelos

---

## 📌 Objetivo

Desenvolver um sistema capaz de **identificar pessoas em tempo real** através de imagens capturadas pela webcam, utilizando redes neurais profundas e técnicas modernas de reconhecimento facial.

---

## 🚀 Funcionalidades

* 📷 Captura de vídeo em tempo real via webcam
* 👤 Detecção automática de rostos
* 🧬 Geração de embeddings faciais (FaceNet)
* 🧠 Reconhecimento por comparação de vetores
* ❓ Identificação de pessoas desconhecidas
* 📊 Exibição de nome + nível de similaridade

---

## 🏗️ Arquitetura do Projeto

```bash
reconhecimento_facial/
│
├── dataset/
│   ├── Pessoa_1/
│   ├── Pessoa_2/
│   └── ...
│
├── register_faces.py        # Geração dos embeddings
├── recognize_webcam.py      # Reconhecimento em tempo real
├── encodings.pkl            # Base de embeddings gerada
├── requirements.txt
└── README.md
```

---

## ⚙️ Tecnologias Utilizadas

* Python 3.x
* OpenCV
* NumPy
* Pillow
* PyTorch
* facenet-pytorch

---

## 🧪 Como Funciona

### 🔹 Etapa 1 — Cadastro de Rostos

As imagens são organizadas na pasta `dataset/`, separadas por pessoa:

```bash
dataset/
 ├── Guilherme/
 │   ├── foto1.jpg
 │   ├── foto2.jpg
 └── Maria/
     ├── foto1.jpg
```

O script:

```bash
python register_faces.py
```

* Detecta os rostos
* Extrai embeddings com FaceNet
* Salva tudo em `encodings.pkl`

---

### 🔹 Etapa 2 — Reconhecimento em Tempo Real

Execute:

```bash
python recognize_webcam.py
```

O sistema:

1. Captura vídeo da webcam
2. Detecta rostos com MTCNN
3. Gera embeddings
4. Compara com os rostos cadastrados
5. Exibe o nome da pessoa na tela

---

## 🧠 Metodologia

O sistema segue o seguinte pipeline:

1. **Detecção Facial**
   Utilizando MTCNN para localizar e alinhar rostos

2. **Extração de Características**
   Uso do modelo FaceNet (InceptionResnetV1) para gerar embeddings (vetores numéricos)

3. **Comparação de Faces**
   Cálculo da **distância euclidiana** entre embeddings

4. **Classificação**
   A menor distância determina a identidade do indivíduo

---

## 📦 Instalação

### 1. Criar ambiente virtual

```bash
python -m venv venv
```

### 2. Ativar ambiente

#### Windows

```bash
venv\Scripts\activate
```

#### Linux/macOS

```bash
source venv/bin/activate
```

### 3. Instalar dependências

```bash
pip install -r requirements.txt
```

---

## 📄 requirements.txt

```txt
opencv-python
numpy
pillow
facenet-pytorch
torch
torchvision
```

---

## ⚖️ Parâmetros Importantes

```python
RECOGNITION_THRESHOLD = 0.90
```

* Valores menores → mais rigoroso
* Valores maiores → mais permissivo

---

## ⚠️ Limitações

* Sensível à iluminação
* Baixa performance com poucas imagens por pessoa
* Pode falhar com:

  * Óculos escuros
  * Máscaras
  * Ângulos extremos

---

## 📈 Melhorias Futuras

* 📊 Integração com banco de dados (MySQL / PostgreSQL)
* 🖥️ Interface gráfica (Tkinter / PyQt)
* 📸 Cadastro via webcam
* 🧾 Sistema de registro de presença
* 🔐 Controle de acesso
* ☁️ Deploy em nuvem

---

## 👨‍💻 Divisão do Trabalho (Sugestão)

* Dataset e coleta de imagens
* Implementação do cadastro de rostos
* Implementação do reconhecimento
* Documentação e testes

---

## 📚 Referências

* FaceNet: A Unified Embedding for Face Recognition and Clustering
* Biblioteca facenet-pytorch
* Documentação OpenCV

---

## 📜 Licença

Este projeto é de uso acadêmico e educacional.

---

## ✨ Autor

Projeto desenvolvido para fins acadêmicos na disciplina de Inteligência Artificial.

---
!pip install opencv-python numpy pillow facenet-pytorch torch torchvision