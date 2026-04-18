print("Скачивание GLiNER для оффлайн использования...")
from gliner2 import GLiNER2

gliner_model = GLiNER2.from_pretrained("fastino/gliner2-multi-v1")
gliner_model.save_pretrained("local_models/gliner")
