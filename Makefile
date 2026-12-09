.PHONY: test demo bench fault-replay recover recover-bench serve

test:
	PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=src python3 -m prop_cav_reduce.cli demo

bench:
	PYTHONPATH=src python3 -m prop_cav_reduce.cli bench --items 1500 --batch-size 50

fault-replay:
	PYTHONPATH=src python3 -m prop_cav_reduce.cli fault-replay

recover:
	PYTHONPATH=src python3 -m prop_cav_reduce.cli recover --items 600

recover-bench:
	PYTHONPATH=src python3 -m prop_cav_reduce.cli recover-bench --items 1000 --batch-size 50

serve:
	PYTHONPATH=src python3 -m prop_cav_reduce.cli serve --host 0.0.0.0 --port 8000
