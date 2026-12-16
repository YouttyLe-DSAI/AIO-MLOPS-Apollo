# IAM for workloads that call AWS APIs, wired to Kubernetes service accounts via EKS Pod Identity.
# Charts must use exactly these namespace/service-account names.

# ---------------------------------------------------------------- Policy documents

data "aws_iam_policy_document" "mlflow" {
  statement {
    sid       = "ListArtifactBucket"
    actions   = ["s3:ListBucket", "s3:GetBucketLocation"]
    resources = [module.mlflow_bucket.arn]
  }
  # No s3:DeleteObject: the org SCP denies it anyway, so MLflow artifact GC will not work.
  statement {
    sid       = "ReadWriteArtifacts"
    actions   = ["s3:GetObject", "s3:PutObject"]
    resources = ["${module.mlflow_bucket.arn}/*"]
  }
}

data "aws_iam_policy_document" "gpu_runner" {
  statement {
    sid       = "EcrLogin"
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"]
  }
  statement {
    sid = "PushTritonImages"
    actions = [
      "ecr:BatchCheckLayerAvailability",
      "ecr:BatchGetImage",
      "ecr:GetDownloadUrlForLayer",
      "ecr:InitiateLayerUpload",
      "ecr:UploadLayerPart",
      "ecr:CompleteLayerUpload",
      "ecr:PutImage",
      "ecr:DescribeImages",
    ]
    resources = [module.ecr["resnet18-triton"].arn] # Serving image only
  }
  statement {
    sid       = "ReadOnnxFromMlflow"
    actions   = ["s3:ListBucket", "s3:GetObject"]
    resources = [module.mlflow_bucket.arn, "${module.mlflow_bucket.arn}/*"]
  }
}

# ---------------------------------------------------------------- Roles

# The aws-ebs-csi-driver add-on creates its own association (see module.addons), so role only.
module "pod_identity_ebs_csi" {
  source = "../../../modules/pod-identity"

  name                = "${var.cluster_name}-ebs-csi"
  cluster_name        = module.eks.name
  managed_policy_arns = ["arn:${local.partition}:iam::aws:policy/service-role/AmazonEBSCSIDriverPolicy"]
}

module "pod_identity_lb_controller" {
  source = "../../../modules/pod-identity"

  name            = "${var.cluster_name}-aws-load-balancer-controller"
  cluster_name    = module.eks.name
  namespace       = "kube-system"
  service_account = "aws-load-balancer-controller"
  # Upstream policy; keep the file version in step with the chart in ../platform.
  inline_policies = {
    AWSLoadBalancerController = file("${path.module}/policies/aws-load-balancer-controller-v3.6.2.json")
  }
}

module "pod_identity_mlflow" {
  source = "../../../modules/pod-identity"

  name            = "${var.cluster_name}-mlflow"
  cluster_name    = module.eks.name
  namespace       = var.mlflow_service_account.namespace
  service_account = var.mlflow_service_account.name
  inline_policies = { MlflowArtifacts = data.aws_iam_policy_document.mlflow.json }
}

module "pod_identity_gpu_runner" {
  source = "../../../modules/pod-identity"

  name            = "${var.cluster_name}-gpu-runner"
  cluster_name    = module.eks.name
  namespace       = var.gpu_runner_service_account.namespace
  service_account = var.gpu_runner_service_account.name
  inline_policies = { BuildAndPushTriton = data.aws_iam_policy_document.gpu_runner.json }
}

# ---------------------------------------------------------------- Model Portal (cost panel)

# Read-only: this month's spend and forecast from the platform's budget (module.budget) and the cost per
# day from Cost Explorer. Budgets is limited to that budget. Cost Explorer has no resource-level or region
# condition: the role can read the whole (shared) account's cost data, although the portal only asks for
# ap-northeast-2. Drop ReadCostAndUsage if that is not acceptable; the portal then shows Budgets figures only.
data "aws_iam_policy_document" "portal" {
  statement {
    sid       = "ReadCostAndUsage"
    actions   = ["ce:GetCostAndUsage"]
    resources = ["*"]
  }
  statement {
    sid       = "ReadPlatformBudget"
    actions   = ["budgets:ViewBudget"]
    resources = [module.budget.arn]
  }
}

module "pod_identity_portal" {
  source = "../../../modules/pod-identity"

  name            = "${var.cluster_name}-portal"
  cluster_name    = module.eks.name
  namespace       = var.portal_service_account.namespace
  service_account = var.portal_service_account.name
  inline_policies = { ReadCost = data.aws_iam_policy_document.portal.json }
}

# ---------------------------------------------------------------- Cluster Autoscaler

# Read-only discovery anywhere; scaling actions only on Auto Scaling groups tagged for this cluster
# (EKS managed node groups carry k8s.io/cluster-autoscaler/<cluster> = owned).
data "aws_iam_policy_document" "cluster_autoscaler" {
  statement {
    sid = "Discover"
    actions = [
      "autoscaling:DescribeAutoScalingGroups",
      "autoscaling:DescribeAutoScalingInstances",
      "autoscaling:DescribeLaunchConfigurations",
      "autoscaling:DescribeScalingActivities",
      "autoscaling:DescribeTags",
      "ec2:DescribeImages",
      "ec2:DescribeInstanceTypes",
      "ec2:DescribeLaunchTemplateVersions",
      "ec2:GetInstanceTypesFromInstanceRequirements",
      "eks:DescribeNodegroup",
    ]
    resources = ["*"]
  }
  statement {
    sid       = "ScaleOwnNodeGroups"
    actions   = ["autoscaling:SetDesiredCapacity", "autoscaling:TerminateInstanceInAutoScalingGroup"]
    resources = ["*"]
    condition {
      test     = "StringEquals"
      variable = "aws:ResourceTag/k8s.io/cluster-autoscaler/${var.cluster_name}"
      values   = ["owned"]
    }
  }
}

module "pod_identity_cluster_autoscaler" {
  source = "../../../modules/pod-identity"

  name            = "${var.cluster_name}-cluster-autoscaler"
  cluster_name    = module.eks.name
  namespace       = "kube-system"
  service_account = "cluster-autoscaler"
  inline_policies = { ClusterAutoscaler = data.aws_iam_policy_document.cluster_autoscaler.json }
}

# ---------------------------------------------------------------- GitHub Actions (release workflow)

locals {
  cluster_arn = "arn:${local.partition}:eks:${var.region}:${local.account_id}:cluster/${var.cluster_name}"
}

data "aws_iam_policy_document" "github_release" {
  statement {
    sid       = "Kubeconfig"
    actions   = ["eks:DescribeCluster"]
    resources = [local.cluster_arn]
  }
  statement {
    sid       = "SkipAlreadyReleasedVersions"
    actions   = ["ecr:DescribeImages"]
    resources = [module.ecr["resnet18-triton"].arn]
  }
  # .github/workflows/portal.yml builds the Model Portal image on the GitHub runner (small CPU-only
  # image; the Serving image is built in-cluster on the L4 instead).
  statement {
    sid       = "EcrLogin"
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"]
  }
  statement {
    sid = "PushModelPortalImage"
    actions = [
      "ecr:BatchCheckLayerAvailability", "ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer",
      "ecr:InitiateLayerUpload", "ecr:UploadLayerPart", "ecr:CompleteLayerUpload", "ecr:PutImage",
    ]
    resources = [module.ecr["model-portal"].arn]
  }
}

# Assumed by .github/workflows/release.yml on main through OIDC: no AWS keys stored in GitHub.
# Inside the cluster it may only edit the release namespace (see namespaced_access in main.tf).
module "github_release_role" {
  source = "../../../modules/github-actions-role"

  name            = "${var.cluster_name}-github-release"
  repository      = var.github_repository
  repository_ids  = var.github_repository_ids
  allowed_refs    = ["refs/heads/main"]
  inline_policies = { Release = data.aws_iam_policy_document.github_release.json }
}
