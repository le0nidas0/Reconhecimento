import cv2
import sqlite3
import numpy as np
from insightface.app import FaceAnalysis


class FaceRegister:
    def __init__(self, db_path="database.db"):
        self.app = FaceAnalysis(name="buffalo_l")
        self.app.prepare(ctx_id=0, det_size=(640, 640))

        self.conn = sqlite3.connect(db_path)
        self.cursor = self.conn.cursor()

        self.cursor.execute("""
        CREATE TABLE IF NOT EXISTS faces (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            embedding BLOB
        )
        """)
        self.conn.commit()

    def normalize(self, embedding):
        """Normaliza o embedding para norma unitária (requisito ArcFace)."""
        norm = np.linalg.norm(embedding)
        if norm == 0:
            return embedding
        return embedding / norm

    def save_embedding(self, name, embedding):
        norm_emb = self.normalize(embedding)
        self.cursor.execute(
            "INSERT INTO faces (name, embedding) VALUES (?, ?)",
            (name, norm_emb.tobytes())
        )
        self.conn.commit()

    def run(self):
        name = input("Digite o nome da pessoa: ").strip()
        if not name:
            print("Nome inválido.")
            return

        cap = cv2.VideoCapture(0)
        collected_embeddings = []
        target = 30

        print(f"Capturando {target} rostos para '{name}'... Pressione Q para sair")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            faces = self.app.get(frame)

            for face in faces:
                if len(collected_embeddings) < target:
                    collected_embeddings.append(face.embedding)

                box = face.bbox.astype(int)
                cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"Capturado: {len(collected_embeddings)}/{target}",
                    (box[0], box[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2
                )

            cv2.imshow("Cadastro", frame)

            if cv2.waitKey(1) & 0xFF == ord('q') or len(collected_embeddings) >= target:
                break

        cap.release()
        cv2.destroyAllWindows()

        if collected_embeddings:

            mean_embedding = np.mean(collected_embeddings, axis=0)
            self.save_embedding(name, mean_embedding)
            print(f"Cadastro concluído! Média de {len(collected_embeddings)} rostos salva para '{name}'.")
        else:
            print("Nenhum rosto capturado.")


if __name__ == "__main__":
    FaceRegister().run()