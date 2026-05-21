import cv2
import sqlite3
import numpy as np
from insightface.app import FaceAnalysis

# Inicializa ArcFace + RetinaFace
app = FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=0)

# Banco de dados
conn = sqlite3.connect("database.db")
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS faces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    embedding BLOB
)
""")

def save_embedding(name, embedding):
    cursor.execute(
        "INSERT INTO faces (name, embedding) VALUES (?, ?)",
        (name, embedding.tobytes())
    )
    conn.commit()

name = input("Digite o nome da pessoa: ")

cap = cv2.VideoCapture(0)
count = 0

print("Capturando rostos... Pressione Q para parar")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    faces = app.get(frame)

    for face in faces:
        emb = face.embedding
        save_embedding(name, emb)
        count += 1

        box = face.bbox.astype(int)
        cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0,255,0), 2)

    cv2.imshow("Cadastro", frame)

    if cv2.waitKey(1) & 0xFF == ord('q') or count >= 20:
        break

cap.release()
cv2.destroyAllWindows()

print(f"{count} rostos cadastrados!")