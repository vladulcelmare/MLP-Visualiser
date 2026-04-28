import random
import torch
import MLP_Classes
import torch.nn.functional as F
import sys
from PySide6.QtWidgets import (
    QApplication, 
    QMainWindow, 
    QWidget, 
    QLabel, 
    QVBoxLayout,
    QPushButton  # adaugă și altele dacă ai nevoie
)

def convert_to_alphabet( file ): # takes the imported file / sample as training input
    chars = sorted(list(set(''.join(file)))) # creates an alphabet based on the characters present

    char_to_integer = {s:i+1 for i,s in enumerate(chars)} # maps to each char an index accordingly
    char_to_integer['@'] = 0 # special token

    integer_to_char = {i:s for s,i in char_to_integer.items()} # inverts (this may be used for generating outputs)




