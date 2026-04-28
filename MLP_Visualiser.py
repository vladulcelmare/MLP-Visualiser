import MLP_Classes
import sys
from PySide6.QtWidgets import QApplication
import MLP_Functionality

def main():
    app = QApplication(sys.argv)
    window = MLP_Classes.MainWindow()

    window.show()

    sys.exit(app.exec())

main()