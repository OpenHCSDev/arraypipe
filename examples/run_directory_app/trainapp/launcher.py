"""Process entry point of trainapp's execution server (``TrainApp.execution_launcher_module``)."""

from arraypipe.runtime.zmq.zmq_execution_server import ZMQExecutionServer
from arraypipe.runtime.zmq.zmq_execution_server_launcher import main

if __name__ == "__main__":
    main(execution_server_type=ZMQExecutionServer)
