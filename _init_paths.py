from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os.path as osp
import sys

def add_path(path):
    if path not in sys.path:
        sys.path.insert(0, path)

this_dir = osp.dirname(__file__)
code_path = osp.join(this_dir, "codes")
add_path(code_path)

print("this_dir: ", this_dir)
print("code_path: ", code_path)