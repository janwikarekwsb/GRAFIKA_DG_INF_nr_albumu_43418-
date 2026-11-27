Zadanie 1 podstawowe operacje na obrazach w pythonie
Program uruchamiam w Google Colab

import cv2
import numpy as np
import matplotlib.pyplot as plt
from google.colab import files

wybieram obraz z komputera
pliki = files.upload()
nazwa = next(iter(pliki))

wczytuję go do programu
dane = np.frombuffer(pliki[nazwa], dtype=np.uint8)
obraz = cv2.imdecode(dane, cv2.IMREAD_COLOR)

if obraz is None:
    raise ValueError("Nie udało się otworzyć obrazu. Wybierz JPG lub PNG.")

print("Wczytany plik:", nazwa)
print("Rozmiar:", obraz.shape[1], "x", obraz.shape[0], "px")


zmieniam kolejność kolorów, żeby obraz wyświetlał się poprawnie
obraz_rgb = cv2.cvtColor(obraz, cv2.COLOR_BGR2RGB)

plt.imshow(obraz_rgb)
plt.title("Obraz oryginalny")
plt.axis("off")
plt.show()


zmniejszam obraz o połowę
obraz_mniejszy = cv2.resize(obraz, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)

zmieniam obraz na skalę szarości
obraz_szary = cv2.cvtColor(obraz_mniejszy, cv2.COLOR_BGR2GRAY)

print("Rozmiar po zmniejszeniu:", obraz_szary.shape[1], "x", obraz_szary.shape[0], "px")


obracam obraz o 90 stopni w prawo
obraz_obrocony = cv2.rotate(obraz_szary, cv2.ROTATE_90_CLOCKWISE)


pokazuję obraz wynikowy
plt.imshow(obraz_obrocony, cmap="gray", vmin=0, vmax=255)
plt.title("Obraz po zmianach")
plt.axis("off")
plt.show()


wyświetlam macierz pikseli
print("Wymiary macierzy:", obraz_obrocony.shape)
print("Macierz obrazu:")
print(obraz_obrocony)

dodatkowo pokazuję fragment, żeby liczby były dobrze widoczne
print("\nFragment macierzy 10 x 10:")
print(obraz_obrocony[:10, :10])

