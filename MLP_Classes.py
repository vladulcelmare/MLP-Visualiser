import random
import torch
import torch.nn.functional as F
import sys
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from PySide6.QtCore import (
    Qt,
    QRectF,
    QLineF,
    QPointF
)
from PySide6.QtWidgets import (
    QApplication, 
    QMainWindow, 
    QWidget,
    QComboBox,
    QLabel, 
    QVBoxLayout,
    QHBoxLayout,
    QTextEdit,
    QTabWidget,
    QPushButton,
    QGraphicsScene,
    QGraphicsView,
    QGraphicsRectItem,
    QGraphicsTextItem,
    QGraphicsLineItem,
    QSplitter,
    QGroupBox,
    QFormLayout,
    QLineEdit
)
from PySide6.QtGui import (
    QPen,
    QBrush,
    QColor,
    QFont,
    QPainter
)

class Linear: # first layer, just matrix mul + bias

    def __init__(self , fan_in , fan_out , bias = True):
        
        self.weight = torch.randn((fan_in,fan_out)) * (5/3)/fan_in**0.5 #kaiming init
        
        if bias == True:
            self.bias = torch.zeros(fan_out)
        else:
            self.bias = None

    def __call__(self , x):
        
        self.out = x @ self.weight # (batch_size, fan_in) * (fan_in, fan_out) = (batch_size, fan_out)
        
        if self.bias is not None: # thanks to pytorch, adds to each line the free term
            self.out += self.bias
        
        return self.out 
    
    def parameters(self):
        return [self.weight] + ([] if self.bias is None else [self.bias])
    
class BatchNorm1d: # batch normalisation

    def __init__(self , dim , eps = 1e-5 , momentum = 0.1):
        
        self.eps = eps # for batch norm
        self.momentum = momentum # for moving average
        self.training = True # if trained later

        self.gamma = torch.ones(dim) # scale
        self.beta = torch.zeros(dim) # shift

        self.running_mean = torch.zeros(dim) # global estimate for example testing later
        self.running_var = torch.ones(dim) 

    def __call__(self, x):
        
        if self.training: # if its training and we have new batch
            xmean = x.mean(0,keepdim=True) # goes thru each feature(column mean, var)
            xvar = x.var(0,keepdim=True)

        else:
            xmean = self.running_mean # not training , use global
            xvar = self.running_var

        xhat = (x - xmean) / torch.sqrt(xvar + self.eps) # formula
        self.out = self.gamma * xhat + self.beta

        if self.training:
            with torch.no_grad(): # calculated with exponential moving avg
                self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * xmean
                self.running_var = (1 - self.momentum) * self.running_var + self.momentum * xvar
        
        return self.out    

    def parameters(self):
        return [self.gamma,self.beta]
     
class Tanh: # simple tanh layer
    
    def __call__(self, x):
        
        self.out = torch.tanh(x)
        return self.out
    
    def parameters(self):
        return []

class Embedding: # attribute embeddings accordingly ; cleaner code
    
    def __init__(self, num_emb, emb_dim):
        self.weight = torch.randn((num_emb , emb_dim))
        
    def __call__(self, indexes):
        
        self.out = self.weight[indexes]
        return self.out
    
    def parameters(self):
        return [self.weight]

class Flatten: # flatten so we can broadcast

    def __call__(self, x):
       
        self.out = x.view(x.shape[0],-1)
        return self.out
    
    def parameters(self):
        return []

class Sequential: # do it in order so we dont have the order exposed

    def __init__(self, layers):
        self.layers = layers
    
    def __call__(self, x):
        
        for layer in self.layers:
            x = layer(x)
        
        self.out = x
        return self.out

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]
    

# classes for window

class Node(QGraphicsRectItem):
    width = 100
    height = 50

    def __init__(self, label, x, y):
        super().__init__(0, 0, self.width, self.height) # QGraphicsRectItem(x, y, width, height)

        self.setPos(x, y) # sets position of node

        self.setBrush(QBrush(QColor("#FFFFFF"))) # white fill
        self.setPen(QPen(QColor("#000000"), 2)) # black border
        
        self._label = QGraphicsTextItem(label, parent=self)
        self._center_label()

    def _center_label(self):
        text_rect = self._label.boundingRect() # takes the bounds of the text
        self._label.setPos((self.width - text_rect.width())/2, (self.height - text_rect.height())/2)
        # sets text to center ( -w/2 -h/2 )

    def center(self) -> QPointF: # for retunr type, we add y since y grows downwards
        return self.pos() + QPointF(self.width / 2, self.height / 2)
 
    def top_port(self) -> QPointF: # goes from most left to top half
        return self.pos() + QPointF(self.width / 2, 0)
 
    def bottom_port(self) -> QPointF: # goes from centre to bottom in straight line
        return self.center() + QPointF(0, self.height / 2)
        
    def connect_to(self, other: "Node"):
        scene = self.scene()
        if scene is None:
            print("Error. Scene hasn't been created yet")
            return

        p1 = self.bottom_port() # bottom mid of n1
        p2 = other.top_port() # top mid of n2

        pen = QPen(QColor("#000000"), 2)
        pen.setCapStyle(Qt.RoundCap)

        scene.addLine(QLineF(p1, p2), pen)

        # arrowhead, nice formula thanks web!
        tip = p2
        ah = 10
        wing1 = QPointF(tip.x() - ah, tip.y() - ah * 0.75)
        wing2 = QPointF(tip.x() + ah, tip.y() - ah * 0.75)

        scene.addLine(QLineF(tip, wing1), pen)
        scene.addLine(QLineF(tip, wing2), pen)


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("MLP Visualiser")
        self.resize(800,600)
        self.create_main_window()

    def create_main_window(self):
        centre = QWidget()
        main_layout = QVBoxLayout()
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tab1 = QWidget()
        self.tab2 = QWidget()
        self.tab3 = QWidget()

        # first tab -> visual plot for layers + graph
        
        self.setup_tab1()
        self.tabs.addTab(self.tab1, "Visualiser")

        # second tab -> hyperparameters + importing

        self.setup_tab2()
        self.tabs.addTab(self.tab2, "Hyperparameters")
        
        # third tab -> manual config + train


        self.tabs.addTab(self.tab3, "Manual Setup")

        
        main_layout.addWidget(self.tabs)

        centre.setLayout(main_layout) 
        self.setCentralWidget(centre)

    def add_layer(self):
        import MLP_Functionality

        manual_layers = [l for l in MLP_Functionality.layers_for_model if l not in ("Embedding", "Flatten")]

        if len(manual_layers) >= 6: # total size is 8, we exclude embedding and flatten so 6 left
            return

        if not MLP_Functionality.layers_for_model: # if empty
            MLP_Functionality.load_layers("Embedding")
            MLP_Functionality.load_layers("Flatten")

        MLP_Functionality.load_layers(self.layer_combo.currentText())

    def build_graph(self):
        import MLP_Functionality

        self.scene.clear()
        MLP_Functionality.create_graph(self.scene)

    def setup_tab1(self):
        
        tab1_layout = QVBoxLayout(self.tab1)

        # top layer
        
        lab1 = QLabel("Select layer type")
        lab1.setAlignment(Qt.AlignCenter)
        lab1.setMaximumHeight(15)
        tab1_layout.addWidget(lab1)

        self.layer_combo = QComboBox()
        self.layer_combo.addItems(["Linear", "Tanh", "BatchNorm1d"])
        tab1_layout.addWidget(self.layer_combo)

        add_b = QPushButton("Add layer")
        add_b.clicked.connect(self.add_layer)
        tab1_layout.addWidget(add_b)

        print_b = QPushButton("Build graph")
        print_b.clicked.connect(self.build_graph)
        tab1_layout.addWidget(print_b)

        # bottom layer with da scene

        split = QSplitter(Qt.Orientation.Horizontal)

        graph_widget = QWidget()
        left_layout = QVBoxLayout(graph_widget)

        self.scene = QGraphicsScene()
        self.view = QGraphicsView(self.scene)
        self.view.setRenderHint(QPainter.Antialiasing)
        self.view.setBackgroundBrush(QBrush(QColor("#FFFFFF")))
        self.view.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        left_layout.addWidget(self.view)

        matplotlib_widget = QWidget()
        right_layout = QVBoxLayout(matplotlib_widget)
        self.figure = Figure(figsize=(5,4))
        self.canvas = FigureCanvasQTAgg(self.figure)
        right_layout.addWidget(self.canvas)

        split.addWidget(graph_widget)
        split.addWidget(matplotlib_widget)
        split.setStretchFactor(0, 3)   # Node view gets more space
        split.setStretchFactor(1, 2)     
        
        tab1_layout.addWidget(split)

    def setup_tab2(self):

        tab2_layout = QVBoxLayout(self.tab2)

        # top layer

        group = QGroupBox("Hyperparameters")
        form = QFormLayout(group)

        lr = QLineEdit()
        epoch = QLineEdit()
        bsize = QLineEdit()
        nnpl = QLineEdit()
        emb = QLineEdit()
        blsize = QLineEdit()

        form.addRow("Learning rate ->", lr)
        form.addRow("Epochs ->", epoch)
        form.addRow("Batch size ->", bsize)
        form.addRow("Neurons per layer ->", nnpl)
        form.addRow("Embeddings for characters ->", emb)
        form.addRow("Block size ->", blsize)

        tab2_layout.addWidget(group)

        # bottom layer with da buttons
        
        selection_layout = QHBoxLayout()
        def_btn = QPushButton("Default")
        sel_btn = QPushButton("Apply")

        selection_layout.addWidget(def_btn)
        selection_layout.addWidget(sel_btn)

        tab2_layout.addLayout(selection_layout)