CXX ?= c++
PYTHON ?= python3
.PHONY: native test

native: syncrev/cosy_ops.so syncrev/gate_paths.so

syncrev/gate_paths.so: syncrev/gate_paths.cpp
	$(CXX) -O3 -shared -fPIC -std=c++17 $< -o $@

syncrev/cosy_ops.so: syncrev/cosy_ops.cpp syncrev/np_select.hpp
	$(CXX) -O3 -shared -fPIC -std=c++17 $< -o $@

test: native
	PYTHONPATH=.:$(PYTHONPATH) $(PYTHON) -B -m unittest discover -s tests -v
	PYTHONPATH=.:$(PYTHONPATH) $(PYTHON) -B experiments/test_sparse.py
