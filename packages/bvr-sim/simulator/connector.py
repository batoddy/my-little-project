"""Tek TCP bağlantısında satır başına bir JSON mesajı gönder/al.

Bu dosya simülasyon veya kayıt yapmaz. Python sunucu, C++ istemcidir.
Mesaj zarfı (Message: kind, tick, data) sözleşmenin parçasıdır: bvr_protocol.message. Burada yalnız TCP taşıması var.
"""
import socket

from bvr_protocol.message import MAX_MESSAGE_BYTES, Message   # noqa: F401  (dışa açık)


# =============================================================================
# BAĞLANTI — Python sunucusu, tek C++ istemcisi
# =============================================================================

class TCPConnection:
    def __init__(self, host, port):
        self.host, self.port = host, port
        self.server = self.connection = self.reader = None

    def __enter__(self):
        """Sunucuyu aç ve tek istemcinin bağlanmasını bekle."""
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            self.server.bind((self.host, self.port))
            self.server.listen(1)
            print(f"C++ bağlantısı bekleniyor: {self.host}:{self.port}", flush=True)
            self.connection, address = self.server.accept()
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.reader = self.connection.makefile("rb")
            print(f"İstemci bağlandı: {address[0]}:{address[1]}", flush=True)
            return self
        except BaseException:
            self.close()
            raise

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self):
        for resource in (self.reader, self.connection, self.server):
            if resource is not None:
                resource.close()
        self.reader = self.connection = self.server = None

    # =========================================================================
    # MESAJ GÖNDERME / ALMA — satır sonu, TCP içindeki mesaj sınırıdır
    # =========================================================================

    def send(self, message):
        """Mesajı tek satır JSON olarak tamamen gönder."""
        line = message.encode()
        if len(line) > MAX_MESSAGE_BYTES:
            raise ValueError("Gönderilecek mesaj 1 MiB sınırını aşıyor.")
        self.connection.sendall(line)

    def receive(self):
        """TCP parçalansa da tam satır gelene kadar bekle."""
        line = self.reader.readline(MAX_MESSAGE_BYTES + 1)
        if not line:
            raise ConnectionError("C++ bağlantısı kapandı; yeni adım uygulanmadı.")
        if len(line) > MAX_MESSAGE_BYTES or not line.endswith(b"\n"):
            raise ValueError("Mesaj tamamlanmadı veya 1 MiB sınırını aşıyor.")
        return Message.decode(line)
