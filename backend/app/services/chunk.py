def chunk_sections(sections, target_words=250):
    chunks = []
    for section in sections:
        words = section["text"].split()
        for start in range(0, len(words), target_words):
            chunks.append({**section, "text": " ".join(words[start:start + target_words])})
    return chunks
