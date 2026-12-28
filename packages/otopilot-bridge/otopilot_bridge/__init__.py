"""otopilot-bridge: C++ otopilotu TCP yerine süreç içinde çalıştıran adaptör.

  native.py      CppBridge: otopilot_bridge.dll'in ctypes katmanı; protokol v3 mesajı girer, mesajı çıkar (oturumsuz)
  controller.py  CppController: oturuma takılan kontrolcü (sim'in TCP geçidinin ikizi) ve sim fabrikası cpp_controller

Yalnız bvr-protocol'e bağımlıdır; simülatör bu paketi bilmez, fabrika yoluyla kullanır.
"""
