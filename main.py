import sys
import os
import threading

sys.path.insert(0, os.getcwd())

from employeeUI.application import create_dash_app

app = create_dash_app()