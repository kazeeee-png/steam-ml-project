<<<<<<< HEAD
# Prediksi Kesuksesan Game Steam Menggunakan Machine Learning

## Deskripsi Project

Project ini merupakan mini project UAS Machine Learning yang bertujuan untuk memprediksi apakah sebuah game di platform Steam termasuk **sukses** atau **tidak sukses** berdasarkan beberapa fitur seperti harga, genre, kategori, achievements, platform, dan tahun rilis.

## Dataset

Dataset yang digunakan adalah **Steam Store Games (Clean Dataset)**.

## Fitur yang Digunakan

* release year
* english
* required age
* achievements
* platforms
* categories
* genres
* price

## Target

Target pada project ini adalah **success**:

* `1` = game sukses
* `0` = game tidak sukses

Target dibuat berdasarkan nilai `owners_numeric` yang dibandingkan dengan nilai median.

## Algoritma

Model machine learning yang digunakan adalah:

* **Random Forest Classifier**

## Library yang Digunakan

* pandas
* numpy
* matplotlib
* seaborn
* scikit-learn

## Cara Menjalankan

1. Install library:

```bash
pip install -r requirements.txt
```

2. Jalankan program:

```bash
python main.py
```

## Output

Program akan menghasilkan:

* confusion matrix
* feature importance
* distribusi kelas success

Semua file output akan tersimpan di folder `output/`.

## Author

* **Nama:** Yusuf Maulana Al Ikhsan
* **NIM:** 25.11.6382
* **Kelas:** 25 IF 02
=======
# steam-ml-project
Final Project UAS Machine Learning - Steam Success Prediction
>>>>>>> 346cc4d7d2e636b381bedeb7c52227cef578c500
