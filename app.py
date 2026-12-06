import os
from werkzeug.utils import secure_filename
from flask import Flask, render_template, request, redirect, url_for, session
from sqliteconnect import get_db, create_table
import pickle



app = Flask(__name__)
app.secret_key = "secret123"



def insert_admin():
    conn = get_db()
    cur = conn.cursor()

    
    ADMIN_NAME = "Admin"
    ADMIN_EMAIL = "admin@example.com"
    ADMIN_PASS = "SuperSecret123"

    cur.execute("SELECT * FROM admin WHERE email=?", (ADMIN_EMAIL,))
    if not cur.fetchone():
        cur.execute(
            "INSERT INTO admin(name,email,password) VALUES(?,?,?)",
            (ADMIN_NAME, ADMIN_EMAIL, ADMIN_PASS)
        )
        conn.commit()
    conn.close()

create_table()     
insert_admin()     

fake_model = pickle.load(open("model_fake.pkl", "rb"))
fake_svm_model = pickle.load(open("model_svm.pkl","rb"))
fake_tfidf = pickle.load(open("tfidf_fake.pkl", "rb"))

sent_model = pickle.load(open("model_sentiment.pkl", "rb"))
sent_svm_model = pickle.load(open("model_sentiment_svm.pkl","rb"))
sent_tfidf = pickle.load(open("tfidf_sentiment.pkl", "rb"))
encoder = pickle.load(open("sentiment_encoder.pkl", "rb"))

@app.route("/")
def home():
    return render_template("landing.html")

@app.route("/register", methods=["GET","POST"])
def register():
    msg=""
    if request.method=="POST":
        name=request.form["name"]
        email=request.form["email"]
        password=request.form["password"]
        cpassword=request.form["cpassword"]
        dob=request.form["dob"]

        if password!=cpassword:
            msg="Passwords do not match!"

        else:
            conn=get_db()
            cur=conn.cursor()

            cur.execute("SELECT * FROM register WHERE email=?",(email,))
            if cur.fetchone():
                msg="Email already exists!"
            else:
                cur.execute(
                    "INSERT INTO register(name,email,password,dob) VALUES(?,?,?,?)",
                    (name,email,password,dob)
                )
                conn.commit()
                msg="Registration Successful! Please login."

            conn.close()

    return render_template("register.html",msg=msg)

@app.route("/login", methods=["GET","POST"])
def login():

    msg = ""

    if request.method == "POST":
        email = request.form["email"]
        password = request.form["password"]

        conn = get_db()
        cur = conn.cursor()

        cur.execute("SELECT * FROM admin WHERE email=? AND password=?", (email, password))
        admin = cur.fetchone()

        if admin:
            session.clear()
            session["user"] = admin["name"]
            session["role"] = "admin"
            conn.close()
            return redirect(url_for("admin_panel"))

        cur.execute("SELECT * FROM register WHERE email=? AND password=?", (email, password))
        user = cur.fetchone()

        if user:
            session.clear()
            session["user"] = user["name"]
            session["role"] = "user"
            conn.close()
            return redirect(url_for("user_panel"))

        msg = "Invalid Email or Password!"
        conn.close()

    return render_template("login.html", msg=msg)

@app.route("/user")
def user_panel():
    if "user" not in session or session.get("role")!="user":
       return redirect(url_for("home"))
    return render_template("user.html",name=session["user"])

@app.route("/admin")
def admin_panel():
    if "user" not in session or session.get("role")!="admin":
       return redirect(url_for("home"))
    return render_template("admin.html",name=session["user"])

@app.route('/shownews')
def shownews():
    conn = get_db()
    cur = conn.cursor()
    cur.execute("SELECT * FROM news ORDER BY id DESC")
    all_news = cur.fetchall()
    conn.close()
    if "user" not in session:
       return redirect(url_for("home"))
    return render_template('shownews.html', news = all_news)

@app.route("/addnews", methods=["GET", "POST"])
def addnews():

    if request.method == "POST":
        title = request.form["title"]
        date = request.form["date"]

        image_file = request.files["image"]
        filename = ""

        if image_file and image_file.filename != "":
            from werkzeug.utils import secure_filename
            import os

            UPLOAD_FOLDER = "static/uploads"
            os.makedirs(UPLOAD_FOLDER, exist_ok=True)

            filename = secure_filename(image_file.filename)
            image_file.save(os.path.join(UPLOAD_FOLDER, filename))

        conn = get_db()
        conn.execute("""
            INSERT INTO news (title, image, date)
            VALUES (?, ?, ?)
        """, (title, filename, date))
        
        conn.commit()
        conn.close()

        return "News Added Successfully!"
    return render_template("addnews.html")

@app.route("/index")
def checker():
    if "user" not in session:
        return redirect(url_for("home"))
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    if "user" not in session:
        return redirect(url_for("home"))

    text = request.form.get("news")

    if not text:
        return render_template("index.html",
                               fake_result="No input provided",
                               sentiment_result="",
                               fake_result_svm="No input provided",
                               sentiment_result_svm="")

    
    fake_vec = fake_tfidf.transform([text])
    fake_pred = fake_model.predict(fake_vec)[0]
    fake_proba = fake_model.predict_proba(fake_vec)
    fake_confidence = round(max(fake_proba[0]) * 100, 2)

    fake_result = "Fake News" if fake_pred == 1 else "Real News"

    fake_svm_pred = fake_svm_model.predict(fake_vec)[0]
    fake_svm_proba = fake_svm_model.predict_proba(fake_vec)
    fake_svm_confidence = round(max(fake_svm_proba[0]) * 100, 2)
    fake_result_svm = "Fake News" if fake_svm_pred == 1 else "Real News"

    sent_vec = sent_tfidf.transform([text])
    sent_pred = sent_model.predict(sent_vec)[0]
    sent_proba = sent_model.predict_proba(sent_vec)
    sent_confidence = round(max(sent_proba[0]) * 100, 2)

    sentiment_result = encoder.inverse_transform([sent_pred])[0].capitalize()

    sent_pred_svm = sent_svm_model.predict(sent_vec)[0]
    sent_svm_proba = sent_svm_model.predict_proba(sent_vec)
    sent_svm_confidence = round(max(sent_svm_proba[0]) * 100, 2)
    sentiment_result_svm = encoder.inverse_transform([sent_pred_svm])[0].capitalize()

    return render_template(
    "index.html",
    fake_result=f"{fake_result} ({fake_confidence}%)",
    fake_result_svm=f"{fake_result_svm} ({fake_svm_confidence}%)",
    sentiment_result=f"{sentiment_result} ({sent_confidence}%)",
    sentiment_result_svm=f"{sentiment_result_svm} ({sent_svm_confidence}%)"
)

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("home"))

if __name__=="__main__":
    app.run(debug=True)