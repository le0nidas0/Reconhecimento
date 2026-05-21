import cv2
import sqlite3
import numpy as np
from insightface.app import FaceAnalysis

# Inicializa modelo
app = FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=0)

# Carregar banco
conn = sqlite3.connect("database.db")
cursor = conn.cursor()

def load_faces():
    cursor.execute("SELECT name, embedding FROM faces")
    data = cursor.fetchall()

    names = []
    embeddings = []

    for name, emb in data:
        names.append(name)
        embeddings.append(np.frombuffer(emb, dtype=np.float32))

    return names, embeddings

def distance(a, b):
    return np.linalg.norm(a - b)

def recognize(embedding, known_embeddings, known_names, threshold=1.0):
    min_dist = float("inf")
    identity = "Desconhecido"

    for emb, name in zip(known_embeddings, known_names):
        dist = distance(embedding, emb)

        if dist < min_dist:
            min_dist = dist
            identity = name

    if min_dist > threshold:
        identity = "Desconhecido"

    return identity, min_dist


names, embeddings = load_faces()

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    faces = app.get(frame)

    for face in faces:
        emb = face.embedding
        name, dist = recognize(emb, embeddings, names)

        box = face.bbox.astype(int)

        cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0,255,0), 2)
        cv2.putText(frame, f"{name} ({dist:.2f})",
                    (box[0], box[1]-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0,255,0), 2)

    cv2.imshow("Reconhecimento ArcFace", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()