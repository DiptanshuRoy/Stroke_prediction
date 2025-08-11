# 🧠 Stroke Prediction Model

This project predicts the likelihood of a patient having a stroke based on medical and demographic data. It includes two implementations:

* **Random Forest Classifier** (Scikit-learn)
* **Deep Learning Neural Network** (PyTorch)

The model is deployed with **Streamlit** for an interactive web-based interface.

---

### 📌 Features

* **Dual Model Approach**: Compare traditional machine learning (Random Forest) with deep learning (PyTorch).
* **User-Friendly Interface**: Built with Streamlit for easy input and instant predictions.
* **Custom Feature Engineering**: Cleaned, preprocessed, and normalized medical data for improved accuracy.
* **Model Persistence**: Saved models in `.pkl` format for quick loading in the app.

---

### 📊 Dataset

* **Source**: Publicly available stroke dataset (e.g., Kaggle).
* **Features**: Age, gender, hypertension, heart disease, marital status, work type, residence type, glucose level, BMI, smoking status, etc.
* **Target**: Binary classification — `1` (stroke) or `0` (no stroke).

---

### ⚙️ Tech Stack

* **Programming Language**: Python
* **Machine Learning**: Scikit-learn (Random Forest), PyTorch (Deep Learning)
* **Data Handling**: Pandas, NumPy
* **Visualization**: Matplotlib, Seaborn
* **Web App**: Streamlit

---

### 🚀 Installation & Setup

1.  **Clone this repository**

    ```bash
    git clone [https://github.com/your-username/stroke-prediction.git](https://github.com/your-username/stroke-prediction.git)
    cd stroke-prediction
    ```

2.  **Create and activate a virtual environment**

    ```bash
    python -m venv venv
    # Windows
    venv\Scripts\activate
    # Mac/Linux
    source venv/bin/activate
    ```

3.  **Install dependencies**

    ```bash
    pip install -r requirements.txt
    ```

4.  **Run the Streamlit app**

    ```bash
    streamlit run app.py
    ```

---

### 📈 Model Training

1.  **Random Forest**
    * Implemented using `RandomForestClassifier` from Scikit-learn.
    * Tuned with `GridSearchCV` for optimal hyperparameters.
2.  **Deep Learning Model**
    * Implemented using PyTorch.
    * Fully connected feedforward neural network.
    * Trained with Adam optimizer & binary cross-entropy loss.

---

### 🖥️ Usage

* Open the Streamlit app in your browser.
* Enter patient details into the form.
* Choose model type (Random Forest or Deep Learning).
* Click **Predict** to see stroke probability.

---

### 📷 Demo Screenshot

(Add an image here showing your Streamlit app in action)

---

### 📜 License

This project is licensed under the MIT License.