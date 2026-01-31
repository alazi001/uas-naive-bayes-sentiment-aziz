# Klasifikasi Sentimen Menggunakan Naive Bayes

Project ini dibuat untuk memenuhi tugas Ujian Akhir Semester (UAS)
pada mata kuliah Natural Language Processing. Sistem yang dibangun
bertujuan untuk mengklasifikasikan teks komentar ke dalam kategori
sentimen positif, netral, dan negatif secara otomatis.

## Identitas Mahasiswa
Nama : Muhammad Al-Aziz  
NIM  : 24146053  

## Deskripsi Singkat
Sistem klasifikasi sentimen ini menggunakan algoritma Multinomial
Naive Bayes untuk menganalisis dan mengelompokkan komentar teks
berdasarkan kecenderungan sentimen yang terkandung di dalamnya.
Sebelum proses klasifikasi, teks akan melalui tahap preprocessing
dan diubah ke dalam bentuk numerik menggunakan metode TF-IDF.

## Cara Menjalankan Program
1. Pastikan seluruh library yang dibutuhkan telah terpasang dengan menjalankan:
pip install -r requirements.txt


2. Jalankan file utama program:


python Aziz.py


## Output
Program akan menampilkan hasil evaluasi model berupa nilai accuracy,
precision, recall, F1-score, serta confusion matrix sebagai indikator
performa sistem klasifikasi sentimen.