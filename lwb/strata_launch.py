"""Receive the Workbench flock's open description before execing Strata.

This helper runs inside the managed systemd unit. Keeping the same flock open
prevents cooperating launchers from racing a Workbench worker crash.
"""

import array
import os
import socket
import sys


def main():
    address, *command = sys.argv[1:]
    descriptors = array.array("i")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(30)
        connection.connect(address)
        message, ancillary, flags, _ = connection.recvmsg(
            1, socket.CMSG_SPACE(descriptors.itemsize)
        )
        if message != b"L" or flags & socket.MSG_CTRUNC:
            raise RuntimeError("GPU lock handoff failed")
        for level, kind, data in ancillary:
            if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                descriptors.frombytes(data[: len(data) - len(data) % descriptors.itemsize])
    if len(descriptors) != 1:
        raise RuntimeError("GPU lock descriptor missing")
    os.set_inheritable(descriptors[0], True)
    os.execv(command[0], command)


if __name__ == "__main__":
    main()
