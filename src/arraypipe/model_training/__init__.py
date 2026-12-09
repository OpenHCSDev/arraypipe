"""Model training on the kernel: one dataset is one model, one step is one stage.

An application activates :class:`~arraypipe.model_training.run_directory.ModelTraining`,
selects :class:`~arraypipe.model_training.run_directory.ModelRunSource` as its
dataset source, and declares its stages either as functions with
:func:`~arraypipe.model_training.stage.training_stage` or as classes deriving
:class:`~arraypipe.model_training.stage.TrainingStage`, whose artifacts compose
over the MRO.
"""
