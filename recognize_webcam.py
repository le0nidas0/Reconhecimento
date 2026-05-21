import pickle
import cv2
import numpy as np
from PIL import Image
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1

# =========================
# CONFIGURAÇÕES
# =========================
ENCODINGS_FILE = "encodings.pkl"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RECOGNITION_THRESHOLD = 0.90  # ajuste fino

# Detector
mtcnn = MTCNN(
    image_size=160,
    margin=20,
    min_face_size=20,
    thresholds=[0.6, 0.7, 0.7],
    factor=0.709,
    post_process=True,
    keep_all=True,
    device=DEVICE
)

# Modelo FaceNet
resnet = InceptionResnetV1(pretrained="vggface2").eval().to(DEVICE)


def load_known_faces():
    with open(ENCODINGS_FILE, "rb") as f:
        data = pickle.load(f)
    return data["embeddings"], data["names"]


def euclidean_distance(a, b):
    return np.linalg.norm(a - b)


def recognize_face(face_embedding, known_embeddings, known_names, threshold=0.90):
    min_dist = float("inf")
    identity = "Desconhecido"

    for emb, name in zip(known_embeddings, known_names):
        dist = euclidean_distance(face_embedding, emb)

        if dist < min_dist:
            min_dist = dist
            identity = name

    if min_dist > threshold:
        identity = "Desconhecido"

    return identity, min_dist


def main():
    try:
        known_embeddings, known_names = load_known_faces()
    except FileNotFoundError:
        print("Arquivo encodings.pkl não encontrado. Rode primeiro o register_faces.py")
        return

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Não foi possível abrir a webcam.")
        return

    print("Pressione 'q' para sair.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Erro ao capturar frame.")
            break

        # OpenCV usa BGR, PIL usa RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_frame)

        # Detecta múltiplos rostos
        boxes, _ = mtcnn.detect(pil_img)

        if boxes is not None:
            faces = mtcnn(pil_img)

            if faces is not None:
                # Se só houver 1 rosto, converter para lista
                if faces.ndim == 3:
                    faces = faces.unsqueeze(0)

                for i, face in enumerate(faces):
                    face = face.unsqueeze(0).to(DEVICE)

                    with torch.no_grad():
                        embedding = resnet(face).squeeze(0).cpu().numpy()

                    name, dist = recognize_face(
                        embedding,
                        known_embeddings,
                        known_names,
                        threshold=RECOGNITION_THRESHOLD
                    )

                    x1, y1, x2, y2 = boxes[i].astype(int)

                    # Desenha retângulo
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    label = f"{name} ({dist:.2f})"
                    cv2.putText(
                        frame,
                        label,
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )

        cv2.imshow("Reconhecimento Facial", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()