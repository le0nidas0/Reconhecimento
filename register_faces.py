import os
import pickle
import numpy as np
from PIL import Image
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1

# =========================
# CONFIGURAÇÕES
# =========================
DATASET_DIR = "dataset"
OUTPUT_FILE = "encodings.pkl"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Detector de rosto
mtcnn = MTCNN(
    image_size=160,
    margin=20,
    min_face_size=20,
    thresholds=[0.6, 0.7, 0.7],
    factor=0.709,
    post_process=True,
    device=DEVICE
)

# Modelo FaceNet
resnet = InceptionResnetV1(pretrained="vggface2").eval().to(DEVICE)


def get_face_embedding(image_path):
    """
    Detecta o rosto na imagem e retorna o embedding facial.
    Retorna None se nenhum rosto for encontrado.
    """
    try:
        img = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"Erro ao abrir {image_path}: {e}")
        return None

    face = mtcnn(img)
    if face is None:
        print(f"Nenhum rosto encontrado em: {image_path}")
        return None

    # Adiciona dimensão de batch
    face = face.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        embedding = resnet(face)

    return embedding.squeeze(0).cpu().numpy()


def main():
    known_embeddings = []
    known_names = []

    if not os.path.exists(DATASET_DIR):
        print(f"Pasta '{DATASET_DIR}' não encontrada.")
        return

    people = os.listdir(DATASET_DIR)

    for person_name in people:
        person_path = os.path.join(DATASET_DIR, person_name)

        if not os.path.isdir(person_path):
            continue

        print(f"\nProcessando pessoa: {person_name}")

        for file_name in os.listdir(person_path):
            image_path = os.path.join(person_path, file_name)

            if not file_name.lower().endswith((".png", ".jpg", ".jpeg")):
                continue

            embedding = get_face_embedding(image_path)

            if embedding is not None:
                known_embeddings.append(embedding)
                known_names.append(person_name)
                print(f"Embedding salvo para: {image_path}")

    data = {
        "embeddings": known_embeddings,
        "names": known_names
    }

    with open(OUTPUT_FILE, "wb") as f:
        pickle.dump(data, f)

    print(f"\nEncodings salvos com sucesso em '{OUTPUT_FILE}'")
    print(f"Total de rostos cadastrados: {len(known_names)}")


if __name__ == "__main__":
    main()