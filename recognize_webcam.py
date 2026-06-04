import cv2
import sqlite3
import numpy as np
from insightface.app import FaceAnalysis


class FaceRecognizer:
    def __init__(self, db_path="database.db", threshold=0.4):
        self.app = FaceAnalysis(name="buffalo_l")
        self.app.prepare(ctx_id=0, det_size=(640, 640))

        self.conn = sqlite3.connect(db_path)
        self.cursor = self.conn.cursor()


        self.threshold = threshold

    def normalize(self, embedding):
        """Normaliza o embedding para norma unitária (requisito ArcFace)."""
        norm = np.linalg.norm(embedding)
        if norm == 0:
            return embedding
        return embedding / norm

    def cosine_distance(self, a, b):
        """
        Distância de cosseno entre dois embeddings JÁ normalizados.
        Resultado: 0 = idênticos, 2 = completamente opostos.
        Para embeddings normalizados: dist = 1 - dot(a, b)
        """
        return 1.0 - np.dot(a, b)

    def load_faces(self):
        self.cursor.execute("SELECT name, embedding FROM faces")
        data = self.cursor.fetchall()

        names = []
        embeddings = []

        for name, emb_blob in data:
            emb = np.frombuffer(emb_blob, dtype=np.float32).copy()
            emb = self.normalize(emb)
            names.append(name)
            embeddings.append(emb)

        return names, embeddings

    def recognize(self, embedding, known_embeddings, known_names):
        if not known_embeddings:
            return "Desconhecido", float("inf")

        embedding = self.normalize(embedding)

        min_dist = float("inf")
        identity = "Desconhecido"

        for emb, name in zip(known_embeddings, known_names):
            dist = self.cosine_distance(embedding, emb)

            if dist < min_dist:
                min_dist = dist
                identity = name

        if min_dist > self.threshold:
            identity = "Desconhecido"

        return identity, min_dist

    def run(self):
        cap = cv2.VideoCapture(0)
        print("Iniciando reconhecimento... Pressione Q para sair")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            names, embeddings = self.load_faces()

            faces = self.app.get(frame)

            for face in faces:
                emb = face.embedding
                name, dist = self.recognize(emb, embeddings, names)

                box = face.bbox.astype(int)
                color = (0, 255, 0) if name != "Desconhecido" else (0, 0, 255)

                cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), color, 2)
                cv2.putText(
                    frame,
                    f"{name} ({dist:.3f})",
                    (box[0], box[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, color, 2
                )

            cv2.imshow("Reconhecimento ArcFace", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    FaceRecognizer(threshold=0.4).run()