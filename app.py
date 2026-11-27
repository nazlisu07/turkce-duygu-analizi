"""Hugging Face Spaces için Gradio demosu."""

import gradio as gr

from src.predict import predict

EXAMPLES = [
    "Ürün çok hızlı geldi, kalitesi beklediğimden de iyi. Kesinlikle tavsiye ederim.",
    "Kargo çok geç geldi, ürün de kırık çıktı. Bir daha almam.",
    "Fiyatına göre idare eder ama kumaşı biraz ince.",
    "Telefonun bataryası bir günü rahat çıkarıyor, kamerası da harika.",
    "Siparişim iptal edildi ve param hâlâ iade edilmedi.",
]


def classify(text: str):
    if not text or not text.strip():
        return {}
    return predict(text)[0]


demo = gr.Interface(
    fn=classify,
    inputs=gr.Textbox(lines=4, label="Ürün yorumu", placeholder="Bir e-ticaret yorumu yazın..."),
    outputs=gr.Label(num_top_classes=2, label="Duygu"),
    examples=EXAMPLES,
    title="🇹🇷 Türkçe Duygu Analizi",
    description="E-ticaret yorumlarıyla ince ayar yapılmış **BERTurk** modeli ile olumlu / olumsuz sınıflandırma.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
