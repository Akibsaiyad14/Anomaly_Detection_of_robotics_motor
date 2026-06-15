from django.db import models

# Create your models here.

# myapp/models.py
from django.utils import timezone
from django.db import models

class TimeDimension(models.Model):
    datetime = models.DateTimeField(primary_key=True, auto_now=True)
    hour = models.IntegerField(null=True, blank=True)
    day_of_week = models.IntegerField(null=True, blank=True)
    day_of_month = models.IntegerField(null=True, blank=True)

    class Meta:
        db_table = 'Time_Dimension'


class MotorDimension(models.Model):
    motor_id = models.AutoField(primary_key=True)
    motor_name = models.CharField(max_length=50, null=True, blank=True)

    class Meta:
        db_table = 'Motor_Dimension'


class FactAnomalies(models.Model):
    anomaly_id = models.BigAutoField(primary_key=True)
    datetime = models.ForeignKey(TimeDimension, on_delete=models.CASCADE, db_column='datetime')
    motor = models.ForeignKey(MotorDimension, on_delete=models.CASCADE, null=True, blank=True)
    anomaly_type = models.CharField(max_length=50, null=True, blank=True)
    Position = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    Speed = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    Torque_Feedback = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    Torque_Feedforward = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    Drive_Current_A = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    Drive_Current_B = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    Drive_DC_Volts = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    IGBT_Temperature = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    motor_speed = models.CharField(max_length=50, null=True, blank=True)
    torque_ratio = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    current_diff = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    Torque_Feedback_lag1 = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    Torque_Feedback_lag2 = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    Torque_Feedback_rolling_mean = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    Torque_Feedback_rolling_std = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    current_ratio = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    temperature_diff = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    hour = models.IntegerField(null=True, blank=True)
    day_of_week = models.IntegerField(null=True, blank=True)
    day_of_month = models.IntegerField(null=True, blank=True)

    class Meta:
        db_table = 'Fact_Anomalies'


class FactCorrelationMatrix(models.Model):
    correlation_id = models.BigAutoField(primary_key=True)
    motor = models.ForeignKey(MotorDimension, on_delete=models.CASCADE, null=True, blank=True)
    attribute1 = models.CharField(max_length=50, null=True, blank=True)
    attribute2 = models.CharField(max_length=50, null=True, blank=True)
    correlation_coefficient = models.DecimalField(max_digits=5, decimal_places=2, null=True, blank=True)

    class Meta:
        db_table = 'Fact_CorrelationMatrix'


class FactPositionvsCurrent(models.Model):
    entry_id = models.BigAutoField(primary_key=True)
    datetime = models.ForeignKey(TimeDimension, on_delete=models.CASCADE, db_column='datetime')
    motor = models.ForeignKey(MotorDimension, on_delete=models.CASCADE, null=True, blank=True)
    Position = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    Drive_Current_A = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    Drive_Current_B = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)

    class Meta:
        db_table = 'Fact_PositionvsCurrent'


class FactPositionvsSpeed(models.Model):
    entry_id = models.BigAutoField(primary_key=True)
    datetime = models.ForeignKey(TimeDimension, on_delete=models.CASCADE, db_column='datetime')
    motor = models.ForeignKey(MotorDimension, on_delete=models.CASCADE, null=True, blank=True)
    Position = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    Speed = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)

    class Meta:
        db_table = 'Fact_PositionvsSpeed'


class ModelResults(models.Model):
    result_id = models.AutoField(primary_key=True)
    motor = models.ForeignKey(MotorDimension, on_delete=models.CASCADE, null=True, blank=True)
    accuracy = models.FloatField(null=True, blank=True)
    classification_report = models.TextField(null=True, blank=True)

    class Meta:
        db_table = 'Model_Results'


class ParametersThreshold(models.Model):
    threshold_id = models.BigAutoField(primary_key=True)
    motor = models.ForeignKey(MotorDimension, on_delete=models.CASCADE, null=True, blank=True)
    motor_speed = models.CharField(max_length=50, null=True, blank=True)
    attribute_name = models.CharField(max_length=50, null=True, blank=True)
    percentile_95 = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    percentile_5 = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    z_score_upper = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    z_score_lower = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)

    class Meta:
        db_table = 'Parameters_Threshold'

class OriginalMotorData(models.Model):
    data_id = models.BigAutoField(primary_key=True)
    datetime = models.DateTimeField(default=timezone.now)
    motor = models.ForeignKey('MotorDimension', on_delete=models.SET_NULL, null=True, blank=True)
    Position = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    Speed = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    Torque_Feedback = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    Torque_Feedforward = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    Drive_Current_A = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    Drive_Current_B = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    Drive_DC_Volts = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    IGBT_Temperature = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    motor_number = models.CharField(max_length=50, null=True, blank=True)
    motor_speed = models.CharField(max_length=50, null=True, blank=True)

    class Meta:
        db_table = 'Original_MotorData'
        indexes = [
            models.Index(fields=['datetime']),
            models.Index(fields=['motor_id']),
        ]

    def __str__(self):
        return f"Data ID: {self.data_id} - Motor ID: {self.motor_id}"