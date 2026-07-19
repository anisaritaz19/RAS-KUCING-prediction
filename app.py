"""
app.py
Entry point aplikasi Flask CatBreedAI.
Mendaftarkan seluruh blueprint (routes), menangani error handler,
dan menyediakan konfigurasi yang siap dijalankan lokal maupun di Railway.
"""

import os

from flask import Flask, render_template

from config import Config
from routes.main_routes import main_bp
from routes.predict_routes import predict_bp
from routes.compare_routes import compare_bp


def create_app():
    app = Flask(__name__)
    app.config.from_object(Config)

    # Pastikan folder-folder penting tersedia saat app pertama kali dijalankan
    os.makedirs(Config.UPLOAD_DIR, exist_ok=True)
    os.makedirs(Config.MODEL_DIR, exist_ok=True)
    os.makedirs(Config.RESULTS_DIR, exist_ok=True)

    app.register_blueprint(main_bp)
    app.register_blueprint(predict_bp)
    app.register_blueprint(compare_bp)

    @app.errorhandler(404)
    def not_found(e):
        return render_template("errors/404.html"), 404

    @app.errorhandler(500)
    def server_error(e):
        return render_template("errors/500.html"), 500

    @app.context_processor
    def inject_globals():
        return {"app_name": "CatBreedAI"}

    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(
        host="0.0.0.0",
        port=port,
        debug=True,
        use_reloader=False
    )