# Step 1: Import necessary libraries and modules
import json
import os
from pathlib import Path

from flask import (
    Flask,
    render_template,
    redirect,
    url_for,
    request,
    flash,
    send_from_directory,
)
from flask_login import (
    LoginManager,
    login_user,
    login_required,
    logout_user,
    current_user,
)
from werkzeug.security import generate_password_hash, check_password_hash

from models import db, User, Student
from forms import RegisterForm, LoginForm
from analysis.pipeline import run_pipeline

BASE_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = BASE_DIR / "outputs"
SUMMARY_JSON_PATH = OUTPUTS_DIR / "tables" / "bio04_summary.json"


# Step 2: Initialize Flask application
app = Flask(__name__, instance_relative_config=True)


# Step 3: Debug logs for development (Optional)
current_working_directory = os.getcwd()
static_folder_path = app.static_folder

print(f"DEBUG: Current working directory: {current_working_directory}")
print(f"DEBUG: Flask static folder: {static_folder_path}")
print(f"DEBUG: Does static folder exist? {os.path.isdir(static_folder_path)}")

css_file_path = os.path.join(static_folder_path, "css", "style.css")
image_file_path = os.path.join(static_folder_path, "images", "TUPlogo.png")

print(f"DEBUG: Expected style.css path: {css_file_path}")
print(f"DEBUG: Does style.css exist? {os.path.exists(css_file_path)}")

print(f"DEBUG: Expected TUPlogo.png path: {image_file_path}")
print(f"DEBUG: Does TUPlogo.png exist? {os.path.exists(image_file_path)}")


# Step 4: Configuration settings
app.config["SECRET_KEY"] = "my-secret-key"
app.config["SQLALCHEMY_DATABASE_URI"] = (
    "sqlite:///" + os.path.join(app.instance_path, "app.db")
)
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False


# Step 5: Initialize database and login manager
db.init_app(app)

login_manager = LoginManager(app)
login_manager.login_view = "login"


# Step 6: User loader function required by Flask-Login
@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


def get_bio04_summary() -> dict:
    """Load bio04_summary.json if available, or generate it via the pipeline."""
    if SUMMARY_JSON_PATH.exists():
        return json.loads(SUMMARY_JSON_PATH.read_text(encoding="utf-8"))
    return run_pipeline()


# Step 7: Define application routes

# Serve generated charts, animations, and summary tables from outputs/
@app.route("/outputs/<path:filename>")
def output_files(filename):
    return send_from_directory(OUTPUTS_DIR, filename)


# Home route
@app.route("/")
def home():
    summary = get_bio04_summary()
    return render_template("home.html", summary=summary)


# Dedicated BIO-04 dashboard route
@app.route("/bio04")
@login_required
def bio04_dashboard():
    summary = get_bio04_summary()
    return render_template("bio04.html", summary=summary)


# About page
@app.route("/about")
def about():
    summary = get_bio04_summary()
    return render_template("about.html", summary=summary)


# Contact page
@app.route("/contact")
def contact():
    return render_template("contact.html")


# Register new user
@app.route("/register", methods=["GET", "POST"])
def register():
    form = RegisterForm()

    # Print Form Validation Result
    if form.validate_on_submit():
        print("Form submitted!")

        existing_user = User.query.filter_by(email=form.email.data).first()
        if existing_user:
            flash("Email already registered.")
            return redirect(url_for("register"))

        hashed_pw = generate_password_hash(form.password.data)

        user = User(
            email=form.email.data,
            password=hashed_pw,
        )

        db.session.add(user)
        db.session.commit()

        flash("Registration successful!")
        return redirect(url_for("login"))
    else:
        print("Validation failed.")

    return render_template("register.html", form=form)


# Login existing user
@app.route("/login", methods=["GET", "POST"])
def login():
    form = LoginForm()

    if form.validate_on_submit():
        user = User.query.filter_by(email=form.email.data).first()

        if user and check_password_hash(user.password, form.password.data):
            login_user(user)
            flash("Logged in successfully.")
            return redirect(url_for("students"))
        else:
            flash("Invalid email or password.")

    return render_template("login.html", form=form)


# Logout user
@app.route("/logout")
@login_required
def logout():
    logout_user()
    flash("You have been logged out.")
    return redirect(url_for("home"))


# Display all students
@app.route("/students")
@login_required
def students():
    student_list = Student.query.all()
    return render_template("students.html", students=student_list)


# Add new student
@app.route("/add-student", methods=["POST"])
@login_required
def add_student():
    name = request.form["name"]
    email = request.form["email"]

    student = Student(
        full_name=name,
        email=email,
    )

    db.session.add(student)
    db.session.commit()

    return redirect(url_for("students"))


# Delete a student
@app.route("/delete-student/<int:id>")
@login_required
def delete_student(id):
    student = Student.query.get_or_404(id)

    db.session.delete(student)
    db.session.commit()

    return redirect(url_for("students"))


# Add 404 Error Handler to app.py
@app.errorhandler(404)
def page_not_found(e):
    return render_template("404.html"), 404


# Step 8: Run application and create database if it does not exist
if __name__ == "__main__":
    if not os.path.exists(os.path.join(app.instance_path, "app.db")):
        os.makedirs(app.instance_path, exist_ok=True)

        with app.app_context():
            db.create_all()

    app.run(debug=True)
