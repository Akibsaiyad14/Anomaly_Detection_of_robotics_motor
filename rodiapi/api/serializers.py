# myapp/serializers.py

from rest_framework import serializers
from .models import FactAnomalies, FactCorrelationMatrix, FactPositionvsCurrent, FactPositionvsSpeed, ModelResults, MotorDimension, ParametersThreshold, TimeDimension, OriginalMotorData

class FactAnomaliesSerializer(serializers.ModelSerializer):
    class Meta:
        model = FactAnomalies
        fields = '__all__'

class FactCorrelationMatrixSerializer(serializers.ModelSerializer):
    class Meta:
        model = FactCorrelationMatrix
        fields = '__all__'

class FactPositionvsCurrentSerializer(serializers.ModelSerializer):
    class Meta:
        model = FactPositionvsCurrent
        fields = '__all__'

class FactPositionvsSpeedSerializer(serializers.ModelSerializer):
    class Meta:
        model = FactPositionvsSpeed
        fields = '__all__'

class ModelResultsSerializer(serializers.ModelSerializer):
    class Meta:
        model = ModelResults
        fields = '__all__'

class MotorDimensionSerializer(serializers.ModelSerializer):
    class Meta:
        model = MotorDimension
        fields = '__all__'

class ParametersThresholdSerializer(serializers.ModelSerializer):
    class Meta:
        model = ParametersThreshold
        fields = '__all__'

class TimeDimensionSerializer(serializers.ModelSerializer):
    class Meta:
        model = TimeDimension
        fields = '__all__'

class OriginalMotorDataSerializer(serializers.ModelSerializer):
    class Meta:
        model = OriginalMotorData
        fields = '__all__'
