import sys
import numpy as np
import pickle
from tensorflow.keras.models import Sequential,load_model
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler




def to_float(raw: str) -> float:
    return float(raw)

def main():
    model = pickle.load(open('model.pkl','rb'))
    std = pickle.load(open('std.pkl','rb'))
    features = pickle.load(open('features.pkl','rb'))
    
    args = sys.argv[1:]
    n_needed = len(features)

    if len(args) != n_needed:
        sys.exit(
            f"Ошибка: нужно ровно {n_needed} значений (по порядку признаков).\n"
            f"Порядок: {', '.join(features)}\n"
            f"Пример: python predict.py " + " ".join(["1.0"] * n_needed)
        )

    try:
        x = [to_float(a) for a in args]
    except ValueError as e:
        sys.exit(f"Ошибка: все аргументы должны быть числами ({e}).")
   


    x_s = std.transform(np.array([x], dtype=np.float32)).astype(np.float32)
    y_s = model.predict(x_s, verbose=0)
    result = y_s[0][0]

    print("Заданные параметры:")
    for name, value in zip(features, x):
        print(f"  {name}: {value:g}")
    print(f"\nСоотношение матрица-наполнитель: {result:.2f}")

if __name__ == "__main__":
    main()