#!/usr/bin/env python3
"""
Simple HTTP server for sentence embeddings using only standard library
"""

import http.server
import socketserver
import json
import urllib.parse
import os
from sentence_transformers import SentenceTransformer
import threading
import traceback

# Global model variable
model = None

def load_model():
    global model
    local_model_path = "./models/bge-large-en-v1.5"
    
    print("Loading model...")
    try:
        if not os.path.exists(local_model_path):
            print("Downloading and saving model...")
            model = SentenceTransformer('BAAI/bge-large-en-v1.5')
            model.save(local_model_path)
            print("Model saved to local path!")
        else:
            print("Loading model from local path...")
            model = SentenceTransformer(local_model_path)
        
        print("Model loaded successfully!")
        return model
    except Exception as e:
        print(f"Failed to load model: {e}")
        return None

# Load model
model = load_model()

class EmbeddingHandler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path == '/gen_vector':
            self.handle_embedding_request()
        else:
            self.send_error(404, "Not Found")
    
    def do_GET(self):
        if self.path == '/health':
            self.handle_health_check()
        elif self.path == '/info':
            self.handle_model_info()
        else:
            self.send_error(404, "Not Found")
    
    def handle_embedding_request(self):
        try:
            # Read request body
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length).decode('utf-8')
            data = json.loads(post_data)
            
            if not data or 'text' not in data:
                self.send_error(400, "Missing 'text' in request body")
                return
            
            text = data['text']
            normalize = data.get('normalize', True)
            
            print(f"Generating embedding for: {text[:50]}...")
            
            if model is None:
                self.send_error(500, "Model not loaded")
                return
            
            # Generate embedding
            embedding = model.encode([text], normalize_embeddings=normalize)
            embedding_list = embedding[0].tolist()
            
            # Prepare response
            response = {
                "text": text,
                "embedding": embedding_list,
                "dimension": len(embedding_list)
            }
            
            print(f"Generated embedding with dimension: {len(embedding_list)}")
            
            # Send response
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(response).encode('utf-8'))
            
        except json.JSONDecodeError:
            self.send_error(400, "Invalid JSON")
        except Exception as e:
            print(f"Error: {str(e)}")
            self.send_error(500, f"Error generating embedding: {str(e)}")
    
    def handle_health_check(self):
        response = {
            "status": "healthy",
            "model_loaded": model is not None,
            "model_name": "BAAI/bge-large-en-v1.5"
        }
        
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps(response).encode('utf-8'))
    
    def handle_model_info(self):
        if model is None:
            response = {"error": "Model not loaded"}
            self.send_response(500)
        else:
            response = {
                "model_name": "BAAI/bge-large-en-v1.5",
                "embedding_dimension": model.get_sentence_embedding_dimension(),
                "max_sequence_length": model.max_seq_length
            }
            self.send_response(200)
        
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps(response).encode('utf-8'))
    
    def log_message(self, format, *args):
        # Reduce log verbosity
        pass

def run_server():
    PORT = 8000
    with socketserver.TCPServer(("", PORT), EmbeddingHandler) as httpd:
        print(f"Serving at port {PORT}")
        print("Endpoints:")
        print("  POST /gen_vector - Generate embedding")
        print("  GET  /health     - Health check")
        print("  GET  /info       - Model info")
        print("\nExample request:")
        print('  curl -X POST "http://localhost:8000/gen_vector" -H "Content-Type: application/json" -d "{\"text\": \"Hello world\"}"')
        print()
        httpd.serve_forever()

if __name__ == '__main__':
    try:
        run_server()
    except KeyboardInterrupt:
        print("\nServer stopped")
    except Exception as e:
        print(f"Server error: {e}")
        traceback.print_exc()