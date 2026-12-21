"""Small framework registry retained for checkpoint loader compatibility."""


class Registry:
    def __init__(self):
        self._registry = {}

    def register(self, key):
        def register_class(cls):
            self._registry[key] = cls
            return cls
        return register_class

    def __getitem__(self, key):
        return self._registry[key]

    def list(self):
        return list(self._registry)


FRAMEWORK_REGISTRY = Registry()
