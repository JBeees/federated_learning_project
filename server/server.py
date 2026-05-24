"""
FL Server - Global Model Aggregator (VM-0 / Server)
"""

import socket
import threading
import pickle
import struct
import numpy as np
import json
import os
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [SERVER] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("server.log"),
    ],
)

HOST        = "0.0.0.0"
PORT        = 9999
NUM_CLIENTS = 4
NUM_ROUNDS  = 10

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def send_data(conn, data):
    length = struct.pack(">I", len(data))
    conn.sendall(length + data)


def recv_data(conn):
    raw_len = _recvall(conn, 4)
    if not raw_len:
        return b""
    length = struct.unpack(">I", raw_len)[0]
    return _recvall(conn, length)


def _recvall(conn, n):
    buf = b""
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return b""
        buf += chunk
    return buf


def federated_averaging(client_updates):
    total_samples  = sum(u["num_samples"] for u in client_updates)
    param_names    = client_updates[0]["weights"].keys()
    global_weights = {}
    for name in param_names:
        weighted_sum = np.zeros_like(client_updates[0]["weights"][name], dtype=np.float64)
        for u in client_updates:
            w = u["num_samples"] / total_samples
            weighted_sum += u["weights"][name] * w
        global_weights[name] = weighted_sum
    return global_weights


class FederatedServer:
    def __init__(self):
        self.global_weights = None
        self.round_results  = []
        self.best_acc       = 0.0

    def handle_client(self, conn, addr, updates, lock, barrier_recv, barrier_send, current_round):
        client_id = None
        try:
            raw       = recv_data(conn)
            update    = pickle.loads(raw)
            client_id = update.get("client_id", str(addr))
            logging.info(
                f"Round {current_round} | Client {client_id} | "
                f"samples={update['num_samples']} | "
                f"acc={update['metrics'].get('accuracy', 0):.4f}"
            )
            with lock:
                updates.append(update)

            barrier_recv.wait()  # tunggu semua client kirim weights
            barrier_send.wait()  # tunggu FedAvg selesai di main thread

            payload = pickle.dumps({
                "global_weights": self.global_weights,
                "round":          current_round,
            })
            send_data(conn, payload)
            logging.info(f"Round {current_round} | Global weights dikirim ke Client {client_id}")

        except Exception as exc:
            logging.error(f"Error client {client_id}: {exc}")
        finally:
            conn.close()

    def run(self):
        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server_sock.bind((HOST, PORT))
        server_sock.listen(NUM_CLIENTS)
        logging.info(f"Server aktif di {HOST}:{PORT} — menunggu {NUM_CLIENTS} client...")

        for rnd in range(1, NUM_ROUNDS + 1):
            logging.info(f"\n{'='*50}")
            logging.info(f"RONDE {rnd}/{NUM_ROUNDS} dimulai")
            logging.info(f"{'='*50}")

            updates      = []
            lock         = threading.Lock()
            barrier_recv = threading.Barrier(NUM_CLIENTS + 1)  # +1 untuk main thread
            barrier_send = threading.Barrier(NUM_CLIENTS + 1)  # +1 untuk main thread
            threads      = []

            for _ in range(NUM_CLIENTS):
                conn, addr = server_sock.accept()
                logging.info(f"Koneksi diterima dari {addr}")
                t = threading.Thread(
                    target=self.handle_client,
                    args=(conn, addr, updates, lock, barrier_recv, barrier_send, rnd),
                    daemon=True,
                )
                t.start()
                threads.append(t)

            barrier_recv.wait()  # main thread tunggu semua client kirim

            # Hitung FedAvg setelah semua weights terkumpul
            self.global_weights = federated_averaging(updates)
            logging.info(f"Round {rnd} | FedAvg selesai")

            avg_acc = np.mean([u["metrics"].get("accuracy", 0) for u in updates])
            if avg_acc > self.best_acc:
                self.best_acc = avg_acc
                path = os.path.join(RESULTS_DIR, "best_global_weights.pkl")
                with open(path, "wb") as f:
                    pickle.dump(self.global_weights, f)
                logging.info(f"Round {rnd} | Best model! acc={avg_acc:.4f} → disimpan")

            barrier_send.wait()  # beri sinyal FedAvg sudah selesai ke semua thread

            for t in threads:
                t.join()

            self.round_results.append({
                "round":   rnd,
                "clients": [
                    {"client_id": u["client_id"], "num_samples": u["num_samples"], "metrics": u["metrics"]}
                    for u in updates
                ],
            })
            logging.info(f"Round {rnd} | Rata-rata akurasi: {avg_acc:.4f}")

        results_path = os.path.join(RESULTS_DIR, "training_results.json")
        with open(results_path, "w") as f:
            json.dump(self.round_results, f, indent=2)
        logging.info(f"\nTraining selesai! Hasil disimpan di {results_path}")
        server_sock.close()


if __name__ == "__main__":
    server = FederatedServer()
    server.run()

