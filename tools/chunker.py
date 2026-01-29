def chunk_text(text, chunk_size=500, overlap=100):
    """
    Smart chunking with overlap to preserve context
    """
    chunks = []
    start = 0
    text_length = len(text)
    
    while start < text_length:
        # Get chunk
        end = start + chunk_size
        
        # If not the last chunk, try to break at sentence boundary
        if end < text_length:
            # Look for sentence endings within the last 100 chars
            chunk_end = text[max(start, end-100):end]
            last_period = chunk_end.rfind('.')
            last_newline = chunk_end.rfind('\n')
            
            # Use the last sentence/paragraph boundary found
            boundary = max(last_period, last_newline)
            if boundary != -1:
                end = max(start, end-100) + boundary + 1
        
        chunk = text[start:end].strip()
        if chunk:  # Only add non-empty chunks
            chunks.append(chunk)
        
        # Move start position with overlap
        start = end - overlap
    
    return chunks
