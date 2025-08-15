ENCODERS = {}
FORECASTERS = {}
SCORERS = {}
REDUCERS = {}

def register(registry, name):
    def _inner(cls):
        registry[name] = cls
        return cls
    return _inner

register_encoder   = lambda name: register(ENCODERS, name)
register_forecaster= lambda name: register(FORECASTERS, name)
register_scorer    = lambda name: register(SCORERS, name)
register_reducer   = lambda name: register(REDUCERS, name)
