class SpecterEmbedder:
    def __init__(self, settings):
        import torch
        from adapters import AutoAdapterModel
        from transformers import AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(settings.embedding_model)
        self.model = AutoAdapterModel.from_pretrained(settings.embedding_model)
        self.model.load_adapter(settings.embedding_adapter, source="hf", load_as="proximity", set_active=True)
        self.model.to(self.device).eval()
        self.batch_size = settings.embedding_batch_size

    def embed(self, texts):
        vectors = []
        for start in range(0, len(texts), self.batch_size):
            inputs = self.tokenizer(texts[start:start + self.batch_size], padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                output = self.model(**inputs)
            vectors.extend(output.last_hidden_state[:, 0, :].cpu().tolist())
        return vectors
