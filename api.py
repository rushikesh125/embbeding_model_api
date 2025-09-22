#!/usr/bin/env python3
"""
Simple HTTP server for sentence embeddings with CORS support and JSON error handling
"""

import http.server
import socketserver
import json
import urllib.parse
import os
from sentence_transformers import SentenceTransformer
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
        print("Traceback:", traceback.format_exc())
        return None

# Load model
model = load_model()

class EmbeddingHandler(http.server.BaseHTTPRequestHandler):
    # CORS headers
    CORS_HEADERS = {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type, Authorization",
    }
    
    def _send_json_response(self, response_code=200, data=None, error=None):
        """Send JSON response with CORS headers"""
        # Prepare response data
        if error:
            response_data = {"error": str(error)}
            response_code = 400 if response_code == 200 else response_code
        elif data is not None:
            response_data = data
        else:
            response_data = {"error": "No data provided"}
            response_code = 500
        
        # Convert to JSON
        response_json = json.dumps(response_data)
        
        # Send headers
        self.send_response(response_code)
        for header, value in self.CORS_HEADERS.items():
            self.send_header(header, value)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(response_json.encode('utf-8'))))
        self.end_headers()
        
        # Send body
        self.wfile.write(response_json.encode('utf-8'))
    
    def do_OPTIONS(self):
        """Handle preflight OPTIONS requests"""
        print(f"Handling OPTIONS request for {self.path}")
        self.send_response(200)
        for header, value in self.CORS_HEADERS.items():
            self.send_header(header, value)
        self.end_headers()
    
    def do_POST(self):
        if self.path == '/gen_vector':
            self.handle_embedding_request()
        else:
            self._send_json_response(404, error="Endpoint not found")
    
    def do_GET(self):
        if self.path == '/health':
            self.handle_health_check()
        elif self.path == '/info':
            self.handle_model_info()
        else:
            self._send_json_response(404, error="Endpoint not found")
    
    def handle_embedding_request(self):
        try:
            # Handle preflight
            if self.headers.get('Access-Control-Request-Method'):
                self.send_response(200)
                for header, value in self.CORS_HEADERS.items():
                    self.send_header(header, value)
                self.end_headers()
                return
            
            # Read request body
            content_length = int(self.headers.get('Content-Length', 0))
            if content_length == 0:
                self._send_json_response(400, error="Empty request body")
                return
                
            post_data = self.rfile.read(content_length).decode('utf-8')
            print(f"📥 Received request: {len(post_data)} bytes")
            
            # Parse JSON
            try:
                data = json.loads(post_data)
            except json.JSONDecodeError as e:
                print(f"❌ Invalid JSON: {e}")
                self._send_json_response(400, error=f"Invalid JSON: {str(e)}")
                return
            
            # Validate request
            if not data or 'text' not in data:
                self._send_json_response(400, error="Missing 'text' field in request body")
                return
            
            text = data['text']
            normalize = data.get('normalize', True)
            
            # Limit text length to prevent issues
            MAX_TEXT_LENGTH = 5000
            if len(text) > MAX_TEXT_LENGTH:
                text = text[:MAX_TEXT_LENGTH] + "... [truncated]"
                print(f"⚠️ Text truncated to {MAX_TEXT_LENGTH} characters")
            
            print(f"🔄 Generating embedding for text ({len(text)} chars): {text[:50]}...")
            
            if model is None:
                self._send_json_response(500, error="Model not loaded. Please restart the server.")
                return
            
            # Generate embedding
            embedding = model.encode([text], normalize_embeddings=normalize)
            embedding_list = embedding[0].tolist()
            
            # Prepare response
            response_data = {
                "text": text,
                "embedding": embedding_list,
                "dimension": len(embedding_list)
            }
            
            print(f"✅ Generated embedding with dimension: {len(embedding_list)}")
            
            # Send successful response
            self._send_json_response(200, data=response_data)
            
        except Exception as e:
            print(f"❌ Error in handle_embedding_request: {str(e)}")
            print("Traceback:", traceback.format_exc())
            self._send_json_response(500, error=f"Internal server error: {str(e)}")
    
    def handle_health_check(self):
        response_data = {
            "status": "healthy",
            "model_loaded": model is not None,
            "model_name": "BAAI/bge-large-en-v1.5",
            "timestamp": self.date_time_string()
        }
        self._send_json_response(200, data=response_data)
    
    def handle_model_info(self):
        if model is None:
            self._send_json_response(500, error="Model not loaded")
        else:
            response_data = {
                "model_name": "BAAI/bge-large-en-v1.5",
                "embedding_dimension": model.get_sentence_embedding_dimension(),
                "max_sequence_length": getattr(model, 'max_seq_length', 512)
            }
            self._send_json_response(200, data=response_data)
    
    def log_message(self, format, *args):
        # Reduce log verbosity
        pass

def run_server():
    PORT = 8000
    with socketserver.TCPServer(("", PORT), EmbeddingHandler) as httpd:
        print(f"🚀 Serving at port {PORT}")
        print("📋 Endpoints:")
        print("   POST  /gen_vector - Generate embedding")
        print("   GET   /health     - Health check") 
        print("   GET   /info       - Model info")
        print("\n✅ CORS enabled - Always returns JSON!")
        print("💡 Test with:")
        print('   curl -X POST "http://localhost:8000/gen_vector" -H "Content-Type: application/json" -d \'{"text": "Hello world"}\'')
        print()
        httpd.serve_forever()

if __name__ == '__main__':
    try:
        run_server()
    except KeyboardInterrupt:
        print("\n👋 Server stopped")
    except Exception as e:
        print(f"💥 Server error: {e}")
        traceback.print_exc()