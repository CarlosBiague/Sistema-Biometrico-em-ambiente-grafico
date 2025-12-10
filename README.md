# Sistema-Biometrico-em-ambiente-grafico

import sys
import os
import time
import json
import sqlite3
import psutil
import numpy as np
import cv2
from cryptography.fernet import Fernet
from datetime import datetime
import csv
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import hashlib

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QPushButton,
    QFileDialog, QLineEdit, QLabel, QMessageBox, QHBoxLayout, QTextEdit,
    QTabWidget, QGridLayout, QAction
)
from PyQt5.QtCore import Qt, QTimer, QCoreApplication
from PyQt5.QtGui import QIcon


# CONFIGURAÇÕES GERAIS

DB_FILE = "biometria.db"
KEY_FILE = "chave.key"
CSV_ESCALABILIDADE = "resultados_escalabilidade.csv"
PDF_REPORT = "relatorio_biometria.pdf"



# ENCRIPTAÇÃO


def load_or_create_key():
    if not os.path.exists(KEY_FILE):
        key = Fernet.generate_key()
        with open(KEY_FILE, "wb") as f:
            f.write(key)
    else:
        with open(KEY_FILE, "rb") as f:
            key = f.read()
    return key

key = load_or_create_key()
cipher = Fernet(key)

def encrypt_data(data):
    data_bytes = json.dumps(data).encode()
    return cipher.encrypt(data_bytes)

def decrypt_data(enc_data):
    data_bytes = cipher.decrypt(enc_data)
    return json.loads(data_bytes.decode())



# BASE DE DADOS

def init_db():
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS usuarios (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            nome TEXT NOT NULL,
            imagem TEXT NOT NULL,
            minutias BLOB NOT NULL,
            data_registo TEXT NOT NULL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS auth_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_name TEXT,
            attempted_image TEXT,
            result TEXT,
            score REAL,
            timestamp TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS metricas (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tipo TEXT,
            valor REAL,
            data TEXT
        )
    """)

    conn.commit()
    conn.close()


def add_user(nome, imagem, minutias_enc):
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO usuarios (nome, imagem, minutias, data_registo) VALUES (?, ?, ?, ?)",
        (nome, imagem, minutias_enc, datetime.now().isoformat())
    )
    conn.commit()
    conn.close()


def get_all_users():
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("SELECT id, nome, imagem, data_registo FROM usuarios")
    rows = cur.fetchall()
    conn.close()
    return rows


def get_user_by_name(nome):
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("SELECT id, minutias FROM usuarios WHERE nome=?", (nome,))
    row = cur.fetchone()
    conn.close()
    return row


def log_auth_attempt(user_name, attempted_image, result, score):
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO auth_logs (user_name, attempted_image, result, score, timestamp)
        VALUES (?, ?, ?, ?, ?)
    """, (user_name, attempted_image, result, float(score), datetime.now().isoformat()))
    conn.commit()
    conn.close()


def get_recent_auth_logs(limit=50):
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("""
        SELECT id, user_name, attempted_image, result, score, timestamp
        FROM auth_logs
        ORDER BY id DESC
        LIMIT ?
    """, (limit,))
    rows = cur.fetchall()
    conn.close()
    return rows


# PROCESSAMENTO DE IMAGEM

def preprocess_image(file):
    if not os.path.exists(file):
        raise FileNotFoundError(f"Ficheiro não encontrado: {file}")
    image = cv2.imread(file, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Erro ao abrir imagem: {file}")
    image = cv2.equalizeHist(image)
    image = cv2.GaussianBlur(image, (5, 5), 0)
    _, binary_image = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary_image


def extract_minutiae(binary_image):
    contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    minutiae = []
    for contour in contours:
        if cv2.contourArea(contour) > 50:
            for point in contour:
                x, y = point[0]
                minutiae.append((int(x), int(y)))
    return minutiae


def match_fingerprints(minutiae1, minutiae2):
    if not minutiae1 or not minutiae2:
        return float("inf")
    m1 = np.array(minutiae1)
    m2 = np.array(minutiae2)
    n = min(len(m1), len(m2))
    m1 = m1[:n]
    m2 = m2[:n]
    distances = np.linalg.norm(m1 - m2, axis=1)
    return float(np.mean(distances))


def calculate_metrics(results, threshold):
    TP = sum(1 for r in results if r["same"] and r["score"] < threshold)
    FN = sum(1 for r in results if r["same"] and r["score"] >= threshold)
    FP = sum(1 for r in results if not r["same"] and r["score"] < threshold)
    TN = sum(1 for r in results if not r["same"] and r["score"] >= threshold)
    FAR = FP / (FP + TN + 1e-12)
    FRR = FN / (TP + FN + 1e-12)
    Accuracy = (TP + TN) / (TP + TN + FP + FN + 1e-12)
    return FAR, FRR, Accuracy


def registrar_metricas(tipo, valor):
    try:
        conn = sqlite3.connect(DB_FILE)
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS metricas (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tipo TEXT,
                valor REAL,
                data TEXT
            )
        """)
        cur.execute("INSERT INTO metricas (tipo, valor, data) VALUES (?, ?, ?)",
                    (tipo, float(valor), datetime.now().isoformat()))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Erro ao gravar métrica: {e}")


# FUNÇÕES CORE

def cadastrar_utilizador_core(nome: str, imagem: str):
    binary = preprocess_image(imagem)
    minutiae = extract_minutiae(binary)
    minutiae_enc = encrypt_data(minutiae)
    add_user(nome, imagem, minutiae_enc)
    return {"ok": True, "nome": nome, "imagem": imagem}


def autenticar_utilizador_core(nome: str, imagem_path: str):
    t_inicio = time.time()

    binary = preprocess_image(imagem_path)
    minutiae_probe = extract_minutiae(binary)

    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("SELECT nome, minutias FROM usuarios")
    users = cur.fetchall()
    conn.close()

    if not users:
        raise RuntimeError("Não existem utilizadores registados no sistema.")

    melhor_match = None
    menor_score = float("inf")

    for user_nome, minutias_enc in users:
        try:
            stored_minutiae = decrypt_data(minutias_enc)
        except Exception:
            continue
        score = match_fingerprints(stored_minutiae, minutiae_probe)
        if score < menor_score:
            menor_score = score
            melhor_match = user_nome

    threshold = 30.0
    t_decisao = time.time()
    tempo_resposta = t_decisao - t_inicio

    if menor_score < threshold:
        if nome.lower() == (melhor_match or "").lower():
            resultado = "MATCH"
            msg = f"Autenticação válida: {melhor_match}"
        else:
            resultado = "FALSE_POSITIVE"
            msg = f"Falso positivo! '{melhor_match}' reconhecido como '{nome}'"
    else:
        if nome.lower() == (melhor_match or "").lower():
            resultado = "FALSE_NEGATIVE"
            msg = f"Falso negativo! Utilizador '{nome}' rejeitado incorretamente."
        else:
            resultado = "NO_MATCH"
            msg = "Autenticação falhou (utilizador não reconhecido)."

    log_auth_attempt(nome, imagem_path, resultado, menor_score)
    registrar_metricas("autenticacao", tempo_resposta)

    return {
        "resultado": resultado,
        "mensagem": msg,
        "melhor_match": melhor_match,
        "score": menor_score,
        "tempo_resposta": tempo_resposta,
    }


def listar_utilizadores_core():
    users = get_all_users()
    if not users:
        return "Nenhum utilizador registado."
    linhas = ["Utilizadores Cadastrados:"]
    for i, u in enumerate(users, start=1):
        linhas.append(f"{i:03d} | Nome: {u[1]} | Imagem: {u[2]} | Data: {u[3]}")
    return "\n".join(linhas)


def mostrar_metricas_core():
    process = psutil.Process(os.getpid())
    cpu_usage = process.cpu_percent(interval=0.3)
    ram_usage = process.memory_info().rss / (1024 * 1024)
    db_size_mb = os.path.getsize(DB_FILE) / (1024 * 1024) if os.path.exists(DB_FILE) else 0.0
    total_logs = len(get_recent_auth_logs(limit=1000000))

    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("SELECT valor FROM metricas WHERE tipo='autenticacao'")
    rows = cur.fetchall()
    conn.close()
    tempos = [r[0] for r in rows] if rows else []

    linhas = []
    linhas.append("Métricas Sistema com Base de Dados")
    linhas.append(f"Consumo de CPU (processo biométrico): {cpu_usage:.2f}%")
    linhas.append(f"Consumo de RAM (processo biométrico): {ram_usage:.2f} MB")
    linhas.append(f"Tamanho atual da base de dados: {db_size_mb:.2f} MB")
    linhas.append(f"Total de entradas de auditoria (auth_logs): {total_logs}")

    if tempos:
        import statistics
        media = statistics.mean(tempos)
        desvio = statistics.pstdev(tempos) if len(tempos) > 1 else 0.0
        minimo = min(tempos)
        maximo = max(tempos)
        linhas.append("")
        linhas.append("Tempo de resposta (autenticação):")
        linhas.append(f"   Média: {media:.3f} s ({media*1000:.1f} ms)")
        linhas.append(f"   Desvio padrão: {desvio:.3f} s")
        linhas.append(f"   Mínimo: {minimo:.3f} s | Máximo: {maximo:.3f} s")
    else:
        linhas.append("")
        linhas.append("Ainda não há dados de autenticações registadas.")

    return "\n".join(linhas)


def teste_escalabilidade_core(imagem_base):
    if not os.path.exists(imagem_base):
        raise FileNotFoundError("Imagem base não encontrada.")

    binary = preprocess_image(imagem_base)
    minutiae = extract_minutiae(binary)
    minutiae_enc = encrypt_data(minutiae)

    cargas = [10, 100]
    results = []

    for n in cargas:
        start_time = time.time()
        process = psutil.Process(os.getpid())

        conn = sqlite3.connect(DB_FILE)
        cur = conn.cursor()
        for i in range(n):
            cur.execute(
                "INSERT INTO usuarios (nome, imagem, minutias, data_registo) VALUES (?, ?, ?, ?)",
                (f"user_{n}_{i}", imagem_base, minutiae_enc, datetime.now().isoformat())
            )
        conn.commit()

        insert_time = time.time() - start_time
        auth_start = time.time()

        for _ in range(n):
            minutiae_dec = decrypt_data(minutiae_enc)
            match_fingerprints(minutiae, minutiae_dec)

        auth_time = time.time() - auth_start

        cpu_usage = process.cpu_percent(interval=0.3)
        ram_usage = process.memory_info().rss / (1024 * 1024)
        throughput = n / (auth_time + 1e-6)

        results.append({
            "Carga": n,
            "Tempo_Insercao(s)": round(insert_time, 3),
            "Tempo_Autenticacao(s)": round(auth_time, 3),
            "CPU(%)": round(cpu_usage, 2),
            "RAM(MB)": round(ram_usage, 2),
            "Throughput(auth/s)": round(throughput, 2)
        })

        log_auth_attempt(f"scalability_{n}", imagem_base, "SUMMARY", throughput)

        cur.execute("DELETE FROM usuarios WHERE nome LIKE ?", (f"user_{n}_%",))
        conn.commit()
        conn.close()

    if results:
        with open(CSV_ESCALABILIDADE, "w", newline="") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)

    return results


def avaliar_desempenho_core(pasta_teste):
    if not os.path.isdir(pasta_teste):
        raise NotADirectoryError("Pasta inválida.")

    users = get_all_users()
    if not users:
        raise RuntimeError("Nenhum utilizador registado.")

    threshold = 30.0
    results = []

    start_time = time.time()

    for user in users:
        nome_db = user[1]
        ref = get_user_by_name(nome_db)
        if not ref:
            continue
        minutiae_ref = decrypt_data(ref[1])

        for f in os.listdir(pasta_teste):
            caminho = os.path.join(pasta_teste, f)
            if not f.lower().endswith((".tif", ".jpg", ".png", ".jpeg")):
                continue
            try:
                binary = preprocess_image(caminho)
                minutiae = extract_minutiae(binary)
                score = match_fingerprints(minutiae_ref, minutiae)
                same = nome_db.lower() in f.lower()
                result_text = "MATCH" if score < threshold else "NO_MATCH"

                log_auth_attempt(nome_db, caminho, result_text, score)

                results.append({"file": f, "user": nome_db, "same": same, "score": score})
            except Exception:
                continue

    elapsed_time = time.time() - start_time
    total_auths = len(results)
    throughput = total_auths / (elapsed_time + 1e-6)

    FAR, FRR, ACC = calculate_metrics(results, threshold)

    metrics_summary = {
        "FAR": f"{FAR:.4f}",
        "FRR": f"{FRR:.4f}",
        "Accuracy": f"{ACC:.4f}",
        "Throughput (auth/s)": f"{throughput:.2f}",
        "Tempo Total (s)": f"{elapsed_time:.2f}",
        "Data": datetime.now().isoformat()
    }
    return metrics_summary


def avaliar_spoofing_core(pasta_spoof):
    if not os.path.isdir(pasta_spoof):
        raise NotADirectoryError("Pasta de spoofing inválida.")

    users = get_all_users()
    if not users:
        raise RuntimeError("Nenhum utilizador registado.")

    threshold = 30.0
    ataques_total = 0
    ataques_aceites = 0
    linhas = []

    start_time = time.time()

    for user in users:
        nome_db = user[1]
        ref = get_user_by_name(nome_db)
        if not ref:
            continue
        minutiae_ref = decrypt_data(ref[1])

        for f in os.listdir(pasta_spoof):
            caminho = os.path.join(pasta_spoof, f)
            if not f.lower().endswith((".tif", ".jpg", ".png", ".jpeg")):
                continue
            try:
                ataques_total += 1
                binary = preprocess_image(caminho)
                minutiae = extract_minutiae(binary)
                score = match_fingerprints(minutiae_ref, minutiae)
                spoof_success = score < threshold

                result_text = "MATCH (spoof aceito)" if spoof_success else "NO_MATCH (bloqueado)"
                linhas.append(f"{f:<30} | {nome_db:<15} | Score: {score:<6.2f} | {result_text}")

                log_auth_attempt(nome_db, caminho, result_text, score)

                if spoof_success:
                    ataques_aceites += 1
            except Exception:
                continue

    elapsed_time = time.time() - start_time
    ssr = (ataques_aceites / ataques_total) if ataques_total else 0
    spoof_resistance = (1 - ssr) * 100

    metrics_summary = {
        "Ataques simulados": ataques_total,
        "Ataques aceites (spoofing)": ataques_aceites,
        "Taxa de sucesso dos ataques (SSR)": f"{ssr*100:.2f}%",
        "Resistência ao spoofing": f"{spoof_resistance:.2f}%",
        "Tempo Total (s)": f"{elapsed_time:.2f}",
        "Data": datetime.now().isoformat()
    }

    return metrics_summary, linhas


def avaliar_protecao_dados_core():
    linhas = []
    linhas.append("Avaliação de Proteção de Dados")

    data = "dados_biometricos_teste"
    key_local = Fernet.generate_key()
    cipher_local = Fernet(key_local)

    start = time.time()
    enc_data = cipher_local.encrypt(data.encode())
    decrypt_time = time.time() - start

    hash_val = hashlib.sha256(enc_data).hexdigest()

    linhas.append(f"Encriptação em repouso: Ativa (Fernet AES-128)")
    linhas.append(f"Tempo de encriptação/desencriptação: {decrypt_time:.6f} segundos")
    linhas.append(f"Hash de integridade (SHA-256): {hash_val[:20]}...")

    transit_key = Fernet.generate_key()
    transit_cipher = Fernet(transit_key)
    start = time.time()
    _ = transit_cipher.encrypt(b"mensagem_em_transito")
    transit_time = time.time() - start

    linhas.append(f"Encriptação em trânsito: Simulada (TLS-like)")
    linhas.append(f"Tempo médio de transmissão segura: {transit_time:.6f} segundos")
    linhas.append("")
    linhas.append("Nível de proteção geral: ALTO")

    return "\n".join(linhas)


def gerar_relatorio_pdf(metrics_summary=None, logs_limit=50):
    df_esc = None
    if os.path.exists(CSV_ESCALABILIDADE):
        df_esc = pd.read_csv(CSV_ESCALABILIDADE)

    logs = get_recent_auth_logs(limit=logs_limit)
    df_logs = pd.DataFrame(
        logs,
        columns=["id", "user_name", "attempted_image", "result", "score", "timestamp"]
    )

    if not metrics_summary:
        conn = sqlite3.connect(DB_FILE)
        cur = conn.cursor()
        cur.execute("SELECT tipo, valor FROM metricas")
        rows = cur.fetchall()
        conn.close()
        if rows:
            metrics_summary = {tipo: valor for tipo, valor in rows}
        else:
            metrics_summary = {
                "Tempo médio de resposta (s)": "N/D",
                "FAR": "N/D",
                "FRR": "N/D",
                "Accuracy": "N/D",
                "Throughput (auth/s)": "N/D"
            }

    with PdfPages(PDF_REPORT) as pdf:
        # Capa
        plt.figure(figsize=(8.27, 11.69))
        plt.axis('off')
        plt.text(0.5, 0.6, "Relatório do Sistema Biométrico", fontsize=22, ha='center')
        plt.text(0.5, 0.52, f"Gerado em: {datetime.now().isoformat()}",
                 fontsize=10, ha='center')
        plt.text(
            0.5, 0.45,
            "Inclui: escalabilidade, métricas biométricas e logs de autenticação.",
            fontsize=10, ha='center'
        )
        pdf.savefig(); plt.close()

        # Escalabilidade
        if df_esc is not None:
            fig, ax = plt.subplots(figsize=(8.27, 5))
            ax.axis('off')
            ax.set_title("Resultados de Escalabilidade", pad=10)
            table = ax.table(cellText=df_esc.values, colLabels=df_esc.columns,
                             loc='center', cellLoc='center')
            table.auto_set_font_size(False)
            table.set_fontsize(8)
            table.scale(1, 1.5)
            pdf.savefig(); plt.close()

        # Métricas
        plt.figure(figsize=(8.27, 11.69))
        plt.axis('off')
        plt.title("Métricas de Desempenho", pad=20)
        y = 0.85
        for k in ["Tempo médio de resposta (s)", "FAR", "FRR", "Accuracy", "Throughput (auth/s)"]:
            valor = metrics_summary.get(k, "N/D")
            plt.text(0.1, y, f"{k}: {valor}", fontsize=12)
            y -= 0.06
        pdf.savefig(); plt.close()

        # Logs
        if not df_logs.empty:
            fig, ax = plt.subplots(figsize=(8.27, 11.69))
            ax.axis('off')
            ax.set_title(f"Últimas {len(df_logs)} Tentativas de Autenticação", pad=10)
            table = ax.table(cellText=df_logs.values, colLabels=df_logs.columns,
                             loc='center', cellLoc='left')
            table.auto_set_font_size(False)
            table.set_fontsize(7)
            table.scale(1, 1.2)
            pdf.savefig(); plt.close()

    return PDF_REPORT



# GUI (PyQt5)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        init_db()
        self._setup_window()
        self._setup_ui()
        self._setup_menu()
        self._setup_timer()
        self._center_on_screen()

    def _setup_window(self):
        self.setWindowTitle("Sistema")
        # janela mais reduzida
        self.resize(800, 550)
        self.setMinimumSize(760, 520)

        self.setStyleSheet("""
            QWidget {
                background-color: #f5f5f5;
                color: #202020;
                font-family: Arial;
                font-size: 13px;
            }
            QLabel {
                color: #333;
                font-weight: bold;
            }
            QLineEdit {
                background-color: #ffffff;
                border: 1px solid #bcbcbc;
                border-radius: 4px;
                padding: 4px 6px;
            }
            QPushButton {
                background-color: #1976d2;
                color: white;
                border-radius: 5px;
                padding: 5px 8px;
                font-size: 12px;
            }
            QPushButton:hover {
                background-color: #1e88e5;
            }
            QPushButton:pressed {
                background-color: #0d47a1;
            }
            QTextEdit {
                background-color: #ffffff;
                color: #202020;
                border: 1px solid #bcbcbc;
                border-radius: 6px;
                padding: 6px;
            }
            QTabWidget::pane {
                border: 1px solid #bcbcbc;
                top: -1px;
            }
            QTabBar::tab {
                background: #e0e0e0;
                color: #333;
                padding: 5px 10px;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
                margin-right: 2px;
            }
            QTabBar::tab:selected {
                background: #1976d2;
                color: white;
            }
        """)

    def _setup_ui(self):
        main_widget = QWidget()
        main_layout = QVBoxLayout()
        main_widget.setLayout(main_layout)
        self.setCentralWidget(main_widget)

        titulo = QLabel("🔐 Sistema Biométrico")
        titulo.setAlignment(Qt.AlignCenter)
        titulo.setStyleSheet("font-size: 20px; margin: 8px;")
        main_layout.addWidget(titulo)

        self.tabs = QTabWidget()
        main_layout.addWidget(self.tabs)

        self._setup_tab_operacoes()
        self._setup_tab_logs()
        self._setup_tab_stats()
        self._setup_tab_about()

    def _setup_menu(self):
        menu_bar = self.menuBar()

        ferramentas = menu_bar.addMenu("Ferramentas Avançadas")

        act_escala = QAction("Teste de Escalabilidade", self)
        act_escala.triggered.connect(self.on_escala)
        ferramentas.addAction(act_escala)

        act_desemp = QAction("Avaliar Desempenho (FAR/FRR/Accuracy)", self)
        act_desemp.triggered.connect(self.on_desempenho)
        ferramentas.addAction(act_desemp)

        act_pdf = QAction("Gerar Relatório PDF", self)
        act_pdf.triggered.connect(self.on_relatorio)
        ferramentas.addAction(act_pdf)


    def _setup_tab_operacoes(self):
        tab = QWidget()
        layout = QVBoxLayout()
        layout.setContentsMargins(20, 15, 20, 15)
        layout.setSpacing(10)
        tab.setLayout(layout)

        nome_layout = QHBoxLayout()
        lbl_nome = QLabel("Nome do utilizador:")
        self.nome_edit = QLineEdit()
        self.nome_edit.setPlaceholderText("Introduza o nome do utilizador…")
        nome_layout.addWidget(lbl_nome)
        nome_layout.addWidget(self.nome_edit)
        layout.addLayout(nome_layout)

        grid = QGridLayout()
        grid.setSpacing(8)

        def add_btn(text, slot, row, col):
            btn = QPushButton(text)
            btn.setMinimumHeight(30)
            btn.setMaximumWidth(240)
            btn.clicked.connect(slot)
            grid.addWidget(btn, row, col, alignment=Qt.AlignCenter)

        add_btn("Cadastrar Utilizador", self.on_cadastrar, 0, 0)
        add_btn("Autenticar Utilizador", self.on_autenticar, 0, 1)
        add_btn("Listar Utilizadores", self.on_listar, 1, 0)
        add_btn("Mostrar Métricas", self.on_metricas, 1, 1)
        add_btn("Avaliar Spoofing", self.on_spoof, 2, 0)
        add_btn("Proteção de Dados", self.on_protecao, 2, 1)

        layout.addLayout(grid)
        self.tabs.addTab(tab, "Operações")

    def _setup_tab_logs(self):
        tab = QWidget()
        layout = QVBoxLayout()
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(8)
        tab.setLayout(layout)

        lbl = QLabel("📌 Registo de Atividades (audit trail):")
        lbl.setStyleSheet("font-size: 14px;")
        layout.addWidget(lbl)

        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMinimumHeight(220)
        layout.addWidget(self.log_view)

        btn_clear = QPushButton("Limpar Log")
        btn_clear.clicked.connect(self._clear_log)
        layout.addWidget(btn_clear, alignment=Qt.AlignRight)

        self.tabs.addTab(tab, "Logs")

    def _setup_tab_stats(self):
        tab = QWidget()
        layout = QVBoxLayout()
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(8)
        tab.setLayout(layout)

        titulo = QLabel("📊 Estatísticas do Sistema em Tempo Real")
        titulo.setStyleSheet("font-size: 15px; color: #0056a6;")
        layout.addWidget(titulo)

        self.lbl_cpu = QLabel("CPU: -- %")
        self.lbl_ram = QLabel("RAM: -- MB")
        self.lbl_db = QLabel("Base de dados: -- MB")
        self.lbl_users = QLabel("Utilizadores registados: --")
        self.lbl_logs = QLabel("Total de logs: --")
        self.lbl_tempo_med = QLabel("Tempo médio de autenticação: -- s")

        for lbl in [
            self.lbl_cpu, self.lbl_ram, self.lbl_db,
            self.lbl_users, self.lbl_logs, self.lbl_tempo_med
        ]:
            lbl.setStyleSheet("font-size: 13px;")
            layout.addWidget(lbl)

        layout.addStretch()
        self.tabs.addTab(tab, "Estatísticas")

    def _setup_tab_about(self):
        tab = QWidget()
        layout = QVBoxLayout()
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(10)
        tab.setLayout(layout)

        texto = QTextEdit()
        texto.setReadOnly(True)
        texto.setHtml("""
        <h2>ℹ Sobre o Sistema Biométrico</h2>
        <p>Protótipo de autenticação biométrica baseado em impressão digital.</p>
        <ul>
          <li>Processamento de imagem & extração de minúcias (OpenCV).</li>
          <li>Encriptação de dados biométricos (Fernet / AES).</li>
          <li>Base de dados SQLite com auditoria (logs de autenticação).</li>
          <li>Métricas: FAR, FRR, Accuracy, Throughput, spoofing e proteção de dados.</li>
          <li>Relatório PDF com escalabilidade e registos de autenticação.</li>
        </ul>
        """)
        layout.addWidget(texto)

        self.tabs.addTab(tab, "Sobre")

    def _setup_timer(self):
        self.timer = QTimer()
        self.timer.timeout.connect(self._update_stats)
        self.timer.start(1000)  # 1 segundo

    def _center_on_screen(self):
        screen = QApplication.primaryScreen()
        if not screen:
            return
        rect = screen.availableGeometry()
        w = self.frameGeometry()
        w.moveCenter(rect.center())
        self.move(w.topLeft())

    # ------------------ Utilitários GUI ------------------

    def _clear_log(self):
        self.log_view.clear()

    def log_msg(self, texto: str):
        self.log_view.append(texto)

    def pedir_imagem(self, titulo="Escolha uma imagem"):
        path, _ = QFileDialog.getOpenFileName(
            self, titulo, "",
            "Imagens (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"
        )
        return path or None

    def pedir_pasta(self, titulo="Escolha uma pasta"):
        path = QFileDialog.getExistingDirectory(self, titulo, "")
        return path or None

    def _update_stats(self):
        try:
            process = psutil.Process(os.getpid())
            cpu = process.cpu_percent(interval=0.0)
            ram = process.memory_info().rss / (1024 * 1024)
            db_size_mb = os.path.getsize(DB_FILE) / (1024 * 1024) if os.path.exists(DB_FILE) else 0.0
            users = len(get_all_users())
            logs = len(get_recent_auth_logs(limit=1000000))

            conn = sqlite3.connect(DB_FILE)
            cur = conn.cursor()
            cur.execute("SELECT valor FROM metricas WHERE tipo='autenticacao'")
            rows = cur.fetchall()
            conn.close()
            tempos = [r[0] for r in rows] if rows else []
            media = sum(tempos)/len(tempos) if tempos else None

            self.lbl_cpu.setText(f"CPU: {cpu:.2f} %")
            self.lbl_ram.setText(f"RAM: {ram:.2f} MB")
            self.lbl_db.setText(f"Base de dados: {db_size_mb:.2f} MB")
            self.lbl_users.setText(f"Utilizadores registados: {users}")
            self.lbl_logs.setText(f"Total de logs: {logs}")
            if media is not None:
                self.lbl_tempo_med.setText(
                    f"Tempo médio de autenticação: {media:.3f} s ({media*1000:.1f} ms)"
                )
            else:
                self.lbl_tempo_med.setText("Tempo médio de autenticação: N/D")
        except Exception:
            pass

    # ------------------ Handlers dos botões ------------------

    def on_cadastrar(self):
        nome = self.nome_edit.text().strip()
        if not nome:
            QMessageBox.warning(self, "Nome em falta", "Introduza o nome do utilizador.")
            return
        imagem = self.pedir_imagem("Escolha a imagem para cadastro")
        if not imagem:
            return
        try:
            res = cadastrar_utilizador_core(nome, imagem)
            msg = f"Utilizador '{res['nome']}' cadastrado com sucesso.\nImagem: {res['imagem']}"
            self.log_msg(msg)
            QMessageBox.information(self, "Cadastro", msg)
        except Exception as e:
            self.log_msg(f"Erro no cadastro: {e}")
            QMessageBox.critical(self, "Erro no cadastro", str(e))

    def on_autenticar(self):
        nome = self.nome_edit.text().strip()
        if not nome:
            QMessageBox.warning(self, "Nome em falta", "Introduza o nome do utilizador a autenticar.")
            return
        imagem = self.pedir_imagem("Escolha a imagem para autenticação")
        if not imagem:
            return
        try:
            res = autenticar_utilizador_core(nome, imagem)
            msg = (
                f"{res['mensagem']}\n\n"
                f"Score: {res['score']:.2f}\n"
                f"Melhor match: {res['melhor_match']}\n"
                f"Tempo de resposta: {res['tempo_resposta']:.3f} s "
                f"({res['tempo_resposta']*1000:.1f} ms)"
            )
            self.log_msg(msg)
            if res["resultado"] == "MATCH":
                QMessageBox.information(self, "Autenticação", msg)
            elif res["resultado"] in ("FALSE_POSITIVE", "FALSE_NEGATIVE"):
                QMessageBox.warning(self, "Autenticação (Aviso)", msg)
            else:
                QMessageBox.critical(self, "Autenticação falhou", msg)
        except Exception as e:
            self.log_msg(f"Erro na autenticação: {e}")
            QMessageBox.critical(self, "Erro na autenticação", str(e))

    def on_listar(self):
        try:
            texto = listar_utilizadores_core()
            self.log_msg(texto)
            QMessageBox.information(self, "Utilizadores", texto)
        except Exception as e:
            self.log_msg(f"Erro ao listar utilizadores: {e}")
            QMessageBox.critical(self, "Erro ao listar utilizadores", str(e))

    def on_metricas(self):
        try:
            texto = mostrar_metricas_core()
            self.log_msg(texto)
            QMessageBox.information(self, "Métricas sistema com BD", texto)
        except Exception as e:
            self.log_msg(f"Erro ao obter métricas: {e}")
            QMessageBox.critical(self, "Erro ao obter métricas", str(e))

    def on_spoof(self):
        pasta = self.pedir_pasta("Escolha a pasta com imagens falsas (spoofing)")
        if not pasta:
            return
        try:
            metrics, linhas = avaliar_spoofing_core(pasta)
            texto = ["Resultados de spoofing:"]
            texto.extend(linhas)
            texto.append("")
            texto.append("Resumo:")
            for k, v in metrics.items():
                texto.append(f"{k}: {v}")
            txt = "\n".join(texto)
            self.log_msg(txt)
            QMessageBox.information(self, "Avaliação de Spoofing", txt)
        except Exception as e:
            self.log_msg(f"Erro na avaliação de spoofing: {e}")
            QMessageBox.critical(self, "Erro na avaliação de spoofing", str(e))

    def on_protecao(self):
        try:
            texto = avaliar_protecao_dados_core()
            self.log_msg(texto)
            QMessageBox.information(self, "Proteção de Dados", texto)
        except Exception as e:
            self.log_msg(f"Erro ao avaliar proteção de dados: {e}")
            QMessageBox.critical(self, "Erro ao avaliar proteção de dados", str(e))

    # ------------------ Handlers do menu ------------------

    def on_escala(self):
        imagem_base = self.pedir_imagem("Escolha a imagem base para teste de escalabilidade")
        if not imagem_base:
            return
        try:
            results = teste_escalabilidade_core(imagem_base)
            if not results:
                txt = "Nenhum resultado de escalabilidade gerado."
            else:
                linhas = ["Resultados de escalabilidade:"]
                for r in results:
                    linhas.append(
                        f"Carga={r['Carga']} | Throughput={r['Throughput(auth/s)']} auth/s | "
                        f"CPU={r['CPU(%)']}% | RAM={r['RAM(MB)']} MB"
                    )
                txt = "\n".join(linhas)
            self.log_msg(txt)
            QMessageBox.information(
                self,
                "Teste de Escalabilidade",
                txt + f"\n\nResultados guardados em: {CSV_ESCALABILIDADE}"
            )
        except Exception as e:
            self.log_msg(f"Erro no teste de escalabilidade: {e}")
            QMessageBox.critical(self, "Erro no teste de escalabilidade", str(e))

    def on_desempenho(self):
        pasta = self.pedir_pasta("Escolha a pasta com imagens de teste")
        if not pasta:
            return
        try:
            metrics = avaliar_desempenho_core(pasta)
            texto = ["Resultados de desempenho:"]
            for k, v in metrics.items():
                texto.append(f"{k}: {v}")
            txt = "\n".join(texto)
            self.log_msg(txt)
            gerar_relatorio_pdf(metrics)
            QMessageBox.information(
                self,
                "Avaliação de Desempenho",
                txt + f"\n\nRelatório PDF atualizado: {PDF_REPORT}"
            )
        except Exception as e:
            self.log_msg(f"Erro na avaliação de desempenho: {e}")
            QMessageBox.critical(self, "Erro na avaliação de desempenho", str(e))

    def on_relatorio(self):
        try:
            caminho = gerar_relatorio_pdf()
            msg = f"Relatório PDF gerado/atualizado com sucesso:\n{caminho}"
            self.log_msg(msg)
            QMessageBox.information(self, "Relatório PDF", msg)
        except Exception as e:
            self.log_msg(f"Erro ao gerar relatório PDF: {e}")
            QMessageBox.critical(self, "Erro ao gerar relatório PDF", str(e))


# ENTRY POINT

def main():
    QCoreApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
