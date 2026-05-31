class FakeTrace:
    def span(self, **kwargs): pass
    def update(self, **kwargs): pass

def create_trace(query: str):
    return FakeTrace()
