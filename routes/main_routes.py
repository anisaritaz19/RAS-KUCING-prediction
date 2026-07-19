"""
main_routes.py
Blueprint untuk halaman statis/informasional: Home, Documentation, About, Contact.
"""

from flask import Blueprint, render_template, request, flash, redirect, url_for

main_bp = Blueprint("main", __name__)


@main_bp.route("/")
def home():
    return render_template("home.html")


@main_bp.route("/documentation")
def documentation():
    return render_template("documentation.html")


@main_bp.route("/about")
def about():
    return render_template("about.html")


@main_bp.route("/contact", methods=["GET", "POST"])
def contact():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip()
        message = request.form.get("message", "").strip()

        if not name or not email or not message:
            flash("Mohon lengkapi semua kolom sebelum mengirim pesan.", "danger")
        else:
            # Catatan: ini adalah form demo (capstone). Untuk produksi,
            # integrasikan dengan layanan email (mis. Flask-Mail/SendGrid).
            flash(f"Terima kasih, {name}! Pesan Anda telah kami terima.", "success")

        return redirect(url_for("main.contact"))

    return render_template("contact.html")
