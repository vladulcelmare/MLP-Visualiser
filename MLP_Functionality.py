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
    QPushButton 
)
# vocab

char_to_integer = {}
integer_to_char = {}

# nn characteristics

block_size = -1
number_of_embeddings = -1
neuron_number_per_layer = -1
split = []
vocab_size = -1

# samples

train_x, train_y = [], []
dev_x, dev_y = [], []
test_x, test_y = [], []

# structure

model = []
layers_for_model = []

# training

max_steps = -1
batch_size = -1
parameters = []
niu = -1
average_loss = -1

def get_default(): # this , upon call, will return the default values I've set from a prev project
    global block_size, number_of_embeddings, neuron_number_per_layer, split

    block_size = 3
    number_of_embeddings = 10
    neuron_number_per_layer = 200
    split = [0.8, 0.9]


def convert_to_alphabet( file ): # takes the imported file / sample as training input
    global char_to_integer, integer_to_char
    chars = sorted(list(set(''.join(file)))) # creates an alphabet based on the characters present

    char_to_integer = {s:i+1 for i,s in enumerate(chars)} # maps to each char an index accordingly
    char_to_integer['@'] = 0 # special token

    integer_to_char = {i:s for s,i in char_to_integer.items()} # inverts (this may be used for generating outputs)


def build_dataset( data ):
    x, y = [], [] # will be tensors that store everything, upon which we will apply the split
                  # x stores the previous block_size char that precede char_to_integer[index]
                  # y stores index
    for part in data:
        context_window = [0] * block_size
        for ch in part + '@':
            ix = char_to_integer[ch]
            x.append(context_window)
            y.append(ix)
            context_window = context_window[1:] + [ix]

    x = torch.tensor(x)
    y = torch.tensor(y)

    return x, y

def apply_split( data ):
    global split, train_x, train_y, dev_x, dev_y

    if split == -1: # i will add more when the time comes
        print("Error, split is default value. Unknown cause of error")
        return


    random.seed(42) # shuffles for more randomness
    random.shuffle(data)

    s1 = int(split[0] * len(data)) # splits into what we have, if default its 80 10 10 cuz s1 is 80, s1-s2 is 90-80=10 then last 10
    s2 = int(split[1] * len(data))
    
    train_x, train_y = build_dataset(data[:s1])
    dev_x, dev_y = build_dataset(data[s1:s2])
    test_x, test_y = build_dataset(data[s2:])

def load_layers( layer ): # helper func to add the layers selected into our future model

    layers_for_model.append(layer)

def create_model(): # create model
    global layers_for_model, model

    model = []
    model.append(MLP_Classes.Embedding(vocab_size, number_of_embeddings))
    model.append(MLP_Classes.Flatten())
    
    fan_in = number_of_embeddings*block_size # this is for first layer after Flatten()

    for layer in layers_for_model:
        if layer == "Linear": # only linear layer changes output to number of neurons afterwards
            model.append(MLP_Classes.Linear(fan_in, neuron_number_per_layer))
            fan_in = neuron_number_per_layer

        if layer == "Tanh":
            model.append(MLP_Classes.Tanh())
        
        if layer == "BatchNorm1d":
            model.append(MLP_Classes.BatchNorm1d(fan_in))

    model = MLP_Classes.Sequential(model) # makes it a sequential obj so when we do model() it goes thru all layers

def train( tx, ty ):
    global model, parameters, max_steps, batch_size, train_x, train_y, niu, average_loss

    with torch.no_grad(): # we dont need gradient, this is just for a lil more accuracy
        for i in reversed(model.layers):
            if isinstance(i,MLP_Classes.Linear):
                i.weight *= 0.1

    parameters = model.parameters()
    for p in parameters: # we need gradient so we make it true
        p.requires_grad = True

    for layer in model.layers: # idk i was told to add this if u press train twice, idk why some1 would tho
        if isinstance(layer,MLP_Classes.BatchNorm1d):
            layer.training = True 
    
    total = 0 # to compute avg loss
    for i in range(max_steps):
        random_index = torch.randint(0, train_x.shape[0], (batch_size, )) # choose random index from 0 to the size of training data, of batch soze
        sample_x, sample_y = train_x[random_index], train_y[random_index]

        logits = model(sample_x)
        loss = F.cross_entropy(logits, sample_y) # computes exponentiation, then normalises by column, then makes NLL and then averages

        for p in parameters: # avoids left over gradients
            p.grad = None
        
        loss.backward() # back propagation

        total += loss.item() # add to total

        learning_rate = niu if i < max_steps * (4/5) else niu/100 # to have more accuracy, lower niu

        for p in parameters: # iterative gradient descent
            p.data -= learning_rate * p.grad 

    average_loss = total/max_steps # to know the average loss of the MLP created

@torch.no_grad()
def compare_loss( split ):
    global model, train_x, train_y, dev_x, dev_y, test_x, test_y, average_loss

    for layer in model.layers: # only batchnorm has this attribute
        if isinstance(layer, MLP_Classes.BatchNorm1d):
            layer.training = False

    x_a, y_a = {'train' :  (train_x, train_y) , 'val' :  (dev_x, dev_y) , 'test' : (test_x, test_y)}[split] # special syntax, creates dictionary
    x_t = model(x_a)

    loss1 = F.cross_entropy(x_t, y_a) # computes on a smaller part, using a global estimate if its batchnorm

    print(abs(loss1.item() - average_loss.item())/abs(loss1.item())) # relative error, i prefer it since it gives %