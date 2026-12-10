import argparse
import json
import os
import sys
import time
import uuid

import boto3
import numpy as np

from src.dataset import BUCKET, PREFIX, REGION, make_window


def resolve_role(arg):
    if arg:
        return arg
    if os.environ.get("SAGEMAKER_ROLE_ARN"):
        return os.environ["SAGEMAKER_ROLE_ARN"]
    try:
        from sagemaker import get_execution_role
    except ImportError:
        from sagemaker.core.helper.session_helper import get_execution_role  # UNVERIFIED | check: python -c "import sagemaker.core.helper.session_helper as m; print(m.get_execution_role)"
    return get_execution_role()


def resolve_image(arg, instance_type):
    if arg:
        return arg
    import torch

    from sagemaker.core import image_uris  # UNVERIFIED | check: python -c "from sagemaker.core import image_uris; help(image_uris.retrieve)"

    return image_uris.retrieve(
        framework="pytorch",
        region=REGION,
        version=torch.__version__.split("+")[0],
        py_version=f"py{sys.version_info.major}{sys.version_info.minor}",
        instance_type=instance_type,
        image_scope="inference",
    )


def deploy_modelbuilder(a, role, image, name):
    from sagemaker.serve.model_builder import ModelBuilder  # UNVERIFIED | check: python -c "import inspect; from sagemaker.serve.model_builder import ModelBuilder as M; print(inspect.signature(M))"

    mb = ModelBuilder(model_path=a.model_data, image_uri=image, role_arn=role)
    mb.build()
    mb.deploy(endpoint_name=name, initial_instance_count=1, instance_type=a.instance_type)


def deploy_boto3(a, role, image, name):
    sm = boto3.client("sagemaker", region_name=REGION)
    sm.create_model(
        ModelName=name,
        ExecutionRoleArn=role,
        PrimaryContainer={"Image": image, "ModelDataUrl": a.model_data},
    )
    sm.create_endpoint_config(
        EndpointConfigName=name,
        ProductionVariants=[
            {
                "VariantName": "AllTraffic",
                "ModelName": name,
                "InstanceType": a.instance_type,
                "InitialInstanceCount": 1,
            }
        ],
    )
    sm.create_endpoint(EndpointName=name, EndpointConfigName=name)


def wait_in_service(name):
    sm = boto3.client("sagemaker", region_name=REGION)
    while True:
        st = sm.describe_endpoint(EndpointName=name)["EndpointStatus"]
        print(st)
        if st == "InService":
            return
        if st == "Failed":
            raise RuntimeError(sm.describe_endpoint(EndpointName=name).get("FailureReason", "Failed"))
        time.sleep(30)


def invoke(name, cls=1, severity=0.9):
    w = make_window(cls, severity, np.random.default_rng())
    rt = boto3.client("sagemaker-runtime", region_name=REGION)
    r = rt.invoke_endpoint(
        EndpointName=name,
        ContentType="application/json",
        Body=json.dumps({"sensor_window": w.tolist()}),
    )
    out = json.loads(r["Body"].read())
    print(json.dumps(out, indent=2))
    return out


def delete(name):
    sm = boto3.client("sagemaker", region_name=REGION)
    for fn, kw in (
        (sm.delete_endpoint, {"EndpointName": name}),
        (sm.delete_endpoint_config, {"EndpointConfigName": name}),
        (sm.delete_model, {"ModelName": name}),
    ):
        try:
            fn(**kw)
        except Exception as e:
            print(e)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-data", default=f"s3://{BUCKET}/{PREFIX}/model/model.tar.gz")
    ap.add_argument("--endpoint-name", default="robotics-pdm-1dcnn")
    ap.add_argument("--instance-type", default="ml.m5.large")
    ap.add_argument("--image-uri", default=None)
    ap.add_argument("--role-arn", default=None)
    ap.add_argument("--invoke-only", action="store_true")
    ap.add_argument("--delete", action="store_true")
    ap.add_argument("--fault-class", type=int, default=1)
    a = ap.parse_args()

    if a.delete:
        delete(a.endpoint_name)
    elif a.invoke_only:
        invoke(a.endpoint_name, a.fault_class)
    else:
        role = resolve_role(a.role_arn)
        image = resolve_image(a.image_uri, a.instance_type)
        print("image:", image)
        try:
            deploy_modelbuilder(a, role, image, a.endpoint_name)
        except Exception as e:
            print("ModelBuilder path failed, falling back to boto3:", repr(e))
            deploy_boto3(a, role, image, f"{a.endpoint_name}-{uuid.uuid4().hex[:6]}")
            a.endpoint_name = f"{a.endpoint_name}"
        wait_in_service(a.endpoint_name) if not a.endpoint_name.endswith("-") else None
        invoke(a.endpoint_name, a.fault_class)
