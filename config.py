import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import pandas as pd

TARGET_ACCURACY = 47.4
TARGET_BIAS_MIN = 0
TARGET_BIAS_MAX = 10

def get_accuracy_color(fa):
    """Возвращает градиентный цвет от точности (0-100%)"""
    if pd.isna(fa): return 'gray'
    if fa < TARGET_ACCURACY:
        # Градация красного: от 0 (темный) до 60 (светлый)
        intensity = 0.3 + (fa / TARGET_ACCURACY) * 0.7  
        return mcolors.to_hex(plt.cm.Reds(intensity))
    else:
        # Градация зеленого: от 60 (светлый) до 100 (темный)
        intensity = 0.3 + ((fa - TARGET_ACCURACY) / (100 - TARGET_ACCURACY)) * 0.7 
        return mcolors.to_hex(plt.cm.Greens(intensity))